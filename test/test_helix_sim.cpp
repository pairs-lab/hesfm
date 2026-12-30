/**
 * @file test_helix_sim.cpp
 * @brief Unit tests of the HELIX teleport simulator: JSON reader, scene
 *        loader, BVH, camera model, renderer, depth noise, grid operations,
 *        path planner, the per-scan ground truth (prepare), the semantic
 *        input model, the mapper adapter, the metrics, the episode runner
 *        and the human replay.
 * @author Anonymous Authors
 * @date 2026
 */

#include <gtest/gtest.h>

#include "helix_sim/bank.h"
#include "helix_sim/bvh.h"
#include "helix_sim/camera.h"
#include "helix_sim/episode.h"
#include "helix_sim/executor.h"
#include "helix_sim/json_min.h"
#include "helix_sim/baselines.h"
#include "helix_sim/helix_policy.h"
#include "helix_sim/layers.h"
#include "helix_sim/localization.h"
#include "helix_sim/mapper_adapter.h"
#include "helix_sim/metrics.h"
#include "helix_sim/navgrid.h"
#include "helix_sim/noise_pool.h"
#include "helix_sim/policies.h"
#include "helix_sim/prepare.h"
#include "helix_sim/replay.h"
#include "helix_sim/scene.h"
#include "helix_sim/semantic_model.h"
#include "helix_sim/sim_config.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <unistd.h>

#include <yaml-cpp/yaml.h>

using namespace helix_sim;

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDeg = kPi / 180.0;

using Faces = std::vector<std::array<int32_t, 3>>;
using Vertices = std::vector<Eigen::Vector3f>;

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

/// Temporary directory removed at scope exit.
struct TempDir {
    std::string path;
    TempDir() {
        const char* base = std::getenv("TMPDIR");
        std::string pattern = std::string(base != nullptr ? base : "/tmp") + "/helix_sim_XXXXXX";
        std::vector<char> buf(pattern.begin(), pattern.end());
        buf.push_back('\0');
        const char* made = mkdtemp(buf.data());
        if (made != nullptr) {
            path = made;
        }
    }
    ~TempDir() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    }
};

void writeText(const std::string& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
}

template <typename T>
void put(std::string& buf, T value) {
    buf.append(reinterpret_cast<const char*>(&value), sizeof(T));
}

/// Binary little-endian PLY in the ScanNet layout.
std::string makePly(const std::vector<Eigen::Vector3f>& positions,
                    const std::vector<std::array<uint8_t, 3>>& colors,
                    const std::vector<uint16_t>* labels, const Faces& faces) {
    std::string s = "ply\nformat binary_little_endian 1.0\ncomment test\n";
    s += "element vertex " + std::to_string(positions.size()) + "\n";
    s += "property float x\nproperty float y\nproperty float z\n";
    s += "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar alpha\n";
    if (labels != nullptr) {
        s += "property ushort label\n";
    }
    s += "element face " + std::to_string(faces.size()) + "\n";
    s += "property list uchar int vertex_indices\nend_header\n";
    for (std::size_t i = 0; i < positions.size(); ++i) {
        put<float>(s, positions[i].x());
        put<float>(s, positions[i].y());
        put<float>(s, positions[i].z());
        put<uint8_t>(s, colors[i][0]);
        put<uint8_t>(s, colors[i][1]);
        put<uint8_t>(s, colors[i][2]);
        put<uint8_t>(s, 255);
        if (labels != nullptr) {
            put<uint16_t>(s, (*labels)[i]);
        }
    }
    for (const auto& f : faces) {
        put<uint8_t>(s, 3);
        put<int32_t>(s, f[0]);
        put<int32_t>(s, f[1]);
        put<int32_t>(s, f[2]);
    }
    return s;
}

/// Random triangle soup in [-extent, extent]^3.
void makeSoup(unsigned seed, int count, double extent, Vertices& vertices, Faces& faces) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> pos(static_cast<float>(-extent),
                                              static_cast<float>(extent));
    std::uniform_real_distribution<float> size(0.05f, 1.5f);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    vertices.clear();
    faces.clear();
    for (int i = 0; i < count; ++i) {
        const Eigen::Vector3f c(pos(rng), pos(rng), pos(rng));
        const float s = size(rng);
        const int32_t base = static_cast<int32_t>(vertices.size());
        for (int k = 0; k < 3; ++k) {
            vertices.push_back(c + s * Eigen::Vector3f(unit(rng), unit(rng), unit(rng)));
        }
        faces.push_back({base, base + 1, base + 2});
    }
}

/// Independent reference: plane intersection + edge functions, every
/// triangle of the ORIGINAL mesh, no shared code with the BVH.
struct RefHit {
    int tri = -1;
    double t = std::numeric_limits<double>::infinity();
    double second_t = std::numeric_limits<double>::infinity();
};

RefHit referenceHit(const Vertices& vertices, const Faces& faces, const Eigen::Vector3d& o,
                    const Eigen::Vector3d& d, double t_max) {
    RefHit best;
    for (std::size_t i = 0; i < faces.size(); ++i) {
        const Eigen::Vector3d a = vertices[faces[i][0]].cast<double>();
        const Eigen::Vector3d b = vertices[faces[i][1]].cast<double>();
        const Eigen::Vector3d c = vertices[faces[i][2]].cast<double>();
        const Eigen::Vector3d n = (b - a).cross(c - a);
        const double denom = n.dot(d);
        if (denom == 0.0) {
            continue;
        }
        const double t = n.dot(a - o) / denom;
        if (!(t > 0.0 && t <= t_max)) {
            continue;
        }
        const Eigen::Vector3d p = o + t * d;
        const double e0 = n.dot((b - a).cross(p - a));
        const double e1 = n.dot((c - b).cross(p - b));
        const double e2 = n.dot((a - c).cross(p - c));
        if (e0 < 0.0 || e1 < 0.0 || e2 < 0.0) {
            continue;
        }
        if (t < best.t) {
            best.second_t = best.t;
            best.t = t;
            best.tri = static_cast<int>(i);
        } else if (t < best.second_t) {
            best.second_t = t;
        }
    }
    return best;
}

/// Axis-aligned room [lo, hi] made of 6 quads (12 triangles), 4 own vertices
/// per quad, normals pointing into the room. Face order: floor, ceiling,
/// -x wall, +x wall, -y wall, +y wall. Labels: floor 1, ceiling 21, walls 0.
/// Instance id = quad index.
Scene makeRoom(const Eigen::Vector3f& lo, const Eigen::Vector3f& hi, bool inward = true) {
    Scene scene;
    scene.name = "room";
    auto quad = [&](const Eigen::Vector3f& a, const Eigen::Vector3f& b, const Eigen::Vector3f& c,
                    const Eigen::Vector3f& d, uint8_t label) {
        // a b c d counter-clockwise seen from inside the room.
        const int32_t base = static_cast<int32_t>(scene.vertices.size());
        const int32_t instance = base / 4;
        scene.vertices.push_back(a);
        scene.vertices.push_back(b);
        scene.vertices.push_back(c);
        scene.vertices.push_back(d);
        for (int k = 0; k < 4; ++k) {
            scene.vertex_sun37.push_back(label);
            scene.vertex_nyu40.push_back(static_cast<uint16_t>(label + 1));
            scene.vertex_instance.push_back(instance);
            scene.colors.push_back({200, 200, 200});
        }
        if (inward) {
            scene.faces.push_back({base, base + 1, base + 2});
            scene.faces.push_back({base, base + 2, base + 3});
        } else {
            scene.faces.push_back({base, base + 2, base + 1});
            scene.faces.push_back({base, base + 3, base + 2});
        }
    };
    const float x0 = lo.x(), y0 = lo.y(), z0 = lo.z(), x1 = hi.x(), y1 = hi.y(), z1 = hi.z();
    using V = Eigen::Vector3f;
    quad(V(x0, y0, z0), V(x1, y0, z0), V(x1, y1, z0), V(x0, y1, z0), 1);   // floor, normal +z
    quad(V(x0, y0, z1), V(x0, y1, z1), V(x1, y1, z1), V(x1, y0, z1), 21);  // ceiling, normal -z
    quad(V(x0, y0, z0), V(x0, y1, z0), V(x0, y1, z1), V(x0, y0, z1), 0);   // -x wall, normal +x
    quad(V(x1, y0, z0), V(x1, y0, z1), V(x1, y1, z1), V(x1, y1, z0), 0);   // +x wall, normal -x
    quad(V(x0, y0, z0), V(x0, y0, z1), V(x1, y0, z1), V(x1, y0, z0), 0);   // -y wall, normal +y
    quad(V(x0, y1, z0), V(x1, y1, z0), V(x1, y1, z1), V(x0, y1, z1), 0);   // +y wall, normal -y
    scene.computeBounds();
    return scene;
}

/// For the room {-3, -2.5, 0} .. {3, 2.5, 2.5}: label and normal axis of each
/// quad, and the signed distance of a point to the quad's plane.
const uint8_t kRoomLabels[6] = {1, 21, 0, 0, 0, 0};
const int kRoomNormalAxis[6] = {2, 2, 0, 0, 1, 1};

double roomPlaneResidual(int quad, const Eigen::Vector3d& point) {
    const double plane[6] = {0.0, 2.5, -3.0, 3.0, -2.5, 2.5};
    return point[kRoomNormalAxis[quad]] - plane[quad];
}

/// A large floor quad at z = 0, normal +z, label floor.
Scene makeFloor(float half_size) {
    Scene scene;
    scene.name = "floor";
    const float h = half_size;
    scene.vertices = {{-h, -h, 0.0f}, {h, -h, 0.0f}, {h, h, 0.0f}, {-h, h, 0.0f}};
    scene.faces = {{0, 1, 2}, {0, 2, 3}};
    scene.vertex_sun37.assign(4, 1);
    scene.vertex_nyu40.assign(4, 2);
    scene.vertex_instance.assign(4, 7);
    scene.colors.assign(4, {100, 100, 100});
    scene.computeBounds();
    return scene;
}

RenderOptions noiseFree() {
    RenderOptions options;
    options.noise.enabled = false;
    return options;
}

}  // namespace

// =============================================================================
// JSON reader
// =============================================================================

TEST(HelixSimJson, ParsesValues) {
    const std::string text =
        "{ \"name\": \"a\\\"b\\n\\u00e9\", \"n\": -1.5e2, \"ok\": true, \"none\": null,\n"
        "  \"ints\": [1, 2, 3], \"mixed\": [1, \"x\", {\"k\": [ ]}], \"empty\": {} }";
    JsonValue v;
    std::string error;
    ASSERT_TRUE(parseJson(text, v, &error)) << error;
    ASSERT_TRUE(v.isObject());
    ASSERT_NE(v.find("name"), nullptr);
    EXPECT_EQ(v.find("name")->string, "a\"b\n\xC3\xA9");
    EXPECT_DOUBLE_EQ(v.find("n")->number, -150.0);
    EXPECT_TRUE(v.find("ok")->boolean);
    EXPECT_TRUE(v.find("none")->isNull());
    const JsonValue* ints = v.find("ints");
    ASSERT_NE(ints, nullptr);
    EXPECT_TRUE(ints->isNumberArray());
    ASSERT_EQ(ints->size(), 3u);
    EXPECT_DOUBLE_EQ(ints->numberAt(2), 3.0);
    const JsonValue* mixed = v.find("mixed");
    ASSERT_EQ(mixed->size(), 3u);
    EXPECT_FALSE(mixed->isNumberArray());
    EXPECT_DOUBLE_EQ(mixed->numberAt(0), 1.0);
    EXPECT_EQ(mixed->at(1)->string, "x");
    EXPECT_EQ(mixed->at(2)->find("k")->size(), 0u);
    EXPECT_EQ(v.find("missing"), nullptr);
    EXPECT_EQ(v.members.size(), 7u);
    EXPECT_EQ(v.members.front().first, "name");  // file order is kept
}

TEST(HelixSimJson, RejectsMalformed) {
    JsonValue v;
    std::string error;
    EXPECT_FALSE(parseJson("{\"a\": 1,}", v, &error));
    EXPECT_FALSE(error.empty());
    EXPECT_FALSE(parseJson("[1, 2", v));
    EXPECT_FALSE(parseJson("{\"a\": 1} x", v));
    EXPECT_FALSE(parseJson("\"abc", v));
    EXPECT_FALSE(parseJson("", v));
    EXPECT_FALSE(parseJson("tru", v));
    EXPECT_FALSE(parseJson("1.", v));
    EXPECT_FALSE(parseJsonFile("/nonexistent/helix_sim.json", v, &error));
}

// =============================================================================
// Label space
// =============================================================================

TEST(HelixSimLabels, Nyu40ToSun37Table) {
    // Same rule as scripts/benchmark/scannet_precompute.py: nyu40 - 1 for
    // 1..37, everything else is ignore.
    EXPECT_EQ(nyu40ToSun37(0), 255);
    for (int nyu = 1; nyu <= 37; ++nyu) {
        EXPECT_EQ(nyu40ToSun37(nyu), nyu - 1);
    }
    EXPECT_EQ(nyu40ToSun37(38), 255);
    EXPECT_EQ(nyu40ToSun37(39), 255);
    EXPECT_EQ(nyu40ToSun37(40), 255);
    EXPECT_EQ(nyu40ToSun37(41), 255);
    EXPECT_EQ(nyu40ToSun37(-1), 255);
    EXPECT_STREQ(sun37Name(0), "wall");
    EXPECT_STREQ(sun37Name(4), "chair");
    EXPECT_STREQ(sun37Name(36), "bag");
    EXPECT_STREQ(sun37Name(255), "ignore");
}

TEST(HelixSimLabels, ProtocolClasses) {
    const std::vector<int> expected = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
                                       10, 11, 13, 15, 23, 27, 32, 33, 35};
    EXPECT_EQ(protocolClasses(), expected);
    // = the ScanNet-20 nyu40 ids that survive the sun37 bridge.
    const int scannet20_nyu40[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33,
                                   34, 36, 39};
    std::vector<int> bridged;
    for (int nyu : scannet20_nyu40) {
        if (nyu40ToSun37(nyu) != kIgnoreLabel) {
            bridged.push_back(nyu40ToSun37(nyu));
        }
    }
    EXPECT_EQ(bridged, expected);
}

// =============================================================================
// PLY and scene loader
// =============================================================================

TEST(HelixSimScene, ReadsTinyPly) {
    TempDir tmp;
    ASSERT_FALSE(tmp.path.empty());
    const std::vector<Eigen::Vector3f> positions = {
        {0.0f, 0.0f, 0.0f}, {1.5f, 0.0f, 0.0f}, {0.0f, -2.25f, 0.0f}, {0.0f, 0.0f, 3.0f}};
    const std::vector<std::array<uint8_t, 3>> colors = {
        {1, 2, 3}, {10, 20, 30}, {100, 110, 120}, {250, 251, 252}};
    const std::vector<uint16_t> labels = {0, 5, 39, 40};
    const Faces faces = {{0, 1, 2}, {0, 2, 3}};

    const std::string with_labels = tmp.path + "/a.labels.ply";
    writeText(with_labels, makePly(positions, colors, &labels, faces));
    PlyMesh mesh;
    std::string error;
    ASSERT_TRUE(readPly(with_labels, mesh, &error)) << error;
    ASSERT_EQ(mesh.positions.size(), 4u);
    ASSERT_EQ(mesh.faces.size(), 2u);
    for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(mesh.positions[i], positions[i]);
        EXPECT_EQ(mesh.colors[i], colors[i]);
        EXPECT_EQ(mesh.labels[i], labels[i]);
    }
    EXPECT_EQ(mesh.faces[0], faces[0]);
    EXPECT_EQ(mesh.faces[1], faces[1]);

    const std::string no_labels = tmp.path + "/a.ply";
    writeText(no_labels, makePly(positions, colors, nullptr, faces));
    ASSERT_TRUE(readPly(no_labels, mesh, &error)) << error;
    EXPECT_TRUE(mesh.labels.empty());
    EXPECT_EQ(mesh.positions[2], positions[2]);
    EXPECT_EQ(mesh.faces[1], faces[1]);
}

TEST(HelixSimScene, RejectsBadPly) {
    TempDir tmp;
    ASSERT_FALSE(tmp.path.empty());
    const std::vector<Eigen::Vector3f> positions = {
        {0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
    const std::vector<std::array<uint8_t, 3>> colors(3, {0, 0, 0});
    PlyMesh mesh;
    std::string error;

    EXPECT_FALSE(readPly(tmp.path + "/missing.ply", mesh, &error));

    const std::string good = makePly(positions, colors, nullptr, {{0, 1, 2}});
    writeText(tmp.path + "/truncated.ply", good.substr(0, good.size() - 5));
    EXPECT_FALSE(readPly(tmp.path + "/truncated.ply", mesh, &error));

    writeText(tmp.path + "/index.ply", makePly(positions, colors, nullptr, {{0, 1, 3}}));
    EXPECT_FALSE(readPly(tmp.path + "/index.ply", mesh, &error));

    writeText(tmp.path + "/ascii.ply",
              "ply\nformat ascii 1.0\nelement vertex 0\nproperty float x\nproperty float y\n"
              "property float z\nelement face 0\nproperty list uchar int vertex_indices\n"
              "end_header\n");
    EXPECT_FALSE(readPly(tmp.path + "/ascii.ply", mesh, &error));

    writeText(tmp.path + "/garbage.ply", "not a ply file");
    EXPECT_FALSE(readPly(tmp.path + "/garbage.ply", mesh, &error));
}

namespace {

/// Write a 6-vertex fake scan. Segments: vertices 0,1 -> seg 10 (chair, obj 0);
/// 2,3 -> seg 20 (wall, obj 3); 4 -> seg 30 (a "cup" = nyu40 40, obj 1);
/// 5 -> seg 99 (not annotated).
void writeFakeScan(const std::string& root, const std::string& scan, bool with_labels_ply,
                   uint16_t label_of_vertex0 = 5) {
    const std::string dir = root + "/scans/" + scan;
    std::filesystem::create_directories(dir);
    const std::vector<Eigen::Vector3f> positions = {
        {1.0f, 0.0f, 0.0f}, {2.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
        {0.0f, 2.0f, 0.5f}, {1.0f, 1.0f, 1.0f}, {3.0f, 3.0f, 3.0f}};
    const std::vector<std::array<uint8_t, 3>> colors = {
        {1, 1, 1}, {2, 2, 2}, {3, 3, 3}, {4, 4, 4}, {5, 5, 5}, {6, 6, 6}};
    const Faces faces = {{0, 1, 2}, {2, 3, 4}, {3, 4, 5}};
    writeText(dir + "/" + scan + "_vh_clean_2.ply", makePly(positions, colors, nullptr, faces));
    if (with_labels_ply) {
        const std::vector<uint16_t> labels = {label_of_vertex0, 5, 1, 1, 40, 0};
        writeText(dir + "/" + scan + "_vh_clean_2.labels.ply",
                  makePly(positions, colors, &labels, faces));
    }
    writeText(dir + "/" + scan + "_vh_clean_2.0.010000.segs.json",
              "{\n\"params\": {\"kThresh\": \"0.0001\"},\n\"sceneId\": \"" + scan +
                  "\",\n\"segIndices\": [10,10,20,20,30,99]\n}\n");
    writeText(dir + "/" + scan + ".aggregation.json",
              "{\n\"sceneId\": \"scannet." + scan + "\",\n\"appId\": \"Aggregator.v2\",\n"
              "\"segGroups\": [\n"
              " {\"id\": 0, \"objectId\": 0, \"segments\": [10], \"label\": \"office chair\"},\n"
              " {\"id\": 1, \"objectId\": 3, \"segments\": [20], \"label\": \"wall\"},\n"
              " {\"id\": 2, \"objectId\": 1, \"segments\": [30], \"label\": \"cup\"}\n"
              "],\n\"segmentsFile\": \"x\"}\n");
    // 90 deg about z, then translate by (10, 20, 30).
    writeText(dir + "/" + scan + ".txt",
              "axisAlignment = 0 -1 0 10 1 0 0 20 0 0 1 30 0 0 0 1 \n"
              "colorHeight = 968\nsceneType = Test\n");
    writeText(root + "/scannetv2-labels.combined.tsv",
              "id\traw_category\tcategory\tcount\tnyu40id\teigen13id\n"
              "1\twall\twall\t8277\t1\t12\n"
              "2\toffice chair\tchair\t4646\t5\t4\n"
              "3\tcup\tcup\t100\t40\t7\n");
}

}  // namespace

TEST(HelixSimScene, LoadsFakeScanWithLabelsPly) {
    TempDir tmp;
    ASSERT_FALSE(tmp.path.empty());
    writeFakeScan(tmp.path, "sceneT_00", true);
    SceneLoadOptions options;
    options.scannet_root = tmp.path;
    options.scan = "sceneT_00";
    Scene scene;
    std::string error;
    ASSERT_TRUE(loadScanNetScene(options, scene, &error)) << error;

    EXPECT_EQ(scene.label_source, LabelSource::LABELS_PLY);
    EXPECT_DOUBLE_EQ(scene.rebuilt_vs_labels_ply, 1.0);
    ASSERT_EQ(scene.numVertices(), 6u);
    ASSERT_EQ(scene.numFaces(), 3u);
    EXPECT_EQ(scene.num_unknown_raw_labels, 0);
    EXPECT_EQ(scene.num_duplicate_segments, 0);

    const std::vector<uint16_t> nyu = {5, 5, 1, 1, 40, 0};
    const std::vector<uint8_t> sun = {4, 4, 0, 0, 255, 255};
    const std::vector<int32_t> inst = {0, 0, 3, 3, 1, -1};
    EXPECT_EQ(scene.vertex_nyu40, nyu);
    EXPECT_EQ(scene.vertex_sun37, sun);
    EXPECT_EQ(scene.vertex_instance, inst);

    // axisAlignment: (x, y, z) -> (-y + 10, x + 20, z + 30)
    EXPECT_TRUE(scene.vertices[0].isApprox(Eigen::Vector3f(10.0f, 21.0f, 30.0f)));
    EXPECT_TRUE(scene.vertices[3].isApprox(Eigen::Vector3f(8.0f, 20.0f, 30.5f)));
    EXPECT_TRUE(scene.vertices[5].isApprox(Eigen::Vector3f(7.0f, 23.0f, 33.0f)));
    EXPECT_TRUE(scene.bbox_min.isApprox(Eigen::Vector3f(7.0f, 20.0f, 30.0f)));
    EXPECT_TRUE(scene.bbox_max.isApprox(Eigen::Vector3f(10.0f, 23.0f, 33.0f)));
    EXPECT_EQ(scene.colors[4][0], 5);

    // Instances sorted by objectId.
    ASSERT_EQ(scene.instances.size(), 3u);
    EXPECT_EQ(scene.instances[0].object_id, 0);
    EXPECT_EQ(scene.instances[1].object_id, 1);
    EXPECT_EQ(scene.instances[2].object_id, 3);
    EXPECT_EQ(scene.instances[0].raw_label, "office chair");
    EXPECT_EQ(scene.instances[0].nyu40, 5);
    EXPECT_EQ(scene.instances[0].sun37, 4);
    EXPECT_EQ(scene.instances[0].num_vertices, 2);
    EXPECT_TRUE(scene.instances[0].centroid.isApprox(Eigen::Vector3f(10.0f, 21.5f, 30.0f)));
    EXPECT_EQ(scene.instances[1].sun37, kIgnoreLabel);
    EXPECT_EQ(scene.instances[2].sun37, 0);
    EXPECT_TRUE(scene.instances[2].bbox_min.isApprox(Eigen::Vector3f(8.0f, 20.0f, 30.0f)));
    EXPECT_TRUE(scene.instances[2].bbox_max.isApprox(Eigen::Vector3f(9.0f, 20.0f, 30.5f)));
    ASSERT_NE(scene.findInstance(3), nullptr);
    EXPECT_EQ(scene.findInstance(3)->raw_label, "wall");
    EXPECT_EQ(scene.findInstance(2), nullptr);

    // Without the alignment the raw coordinates come back.
    options.apply_axis_alignment = false;
    ASSERT_TRUE(loadScanNetScene(options, scene, &error)) << error;
    EXPECT_TRUE(scene.vertices[0].isApprox(Eigen::Vector3f(1.0f, 0.0f, 0.0f)));
}

TEST(HelixSimScene, RebuildsLabelsWithoutLabelsPly) {
    TempDir tmp;
    ASSERT_FALSE(tmp.path.empty());
    writeFakeScan(tmp.path, "sceneT_01", false);
    SceneLoadOptions options;
    options.scannet_root = tmp.path;
    options.scan = "sceneT_01";
    Scene scene;
    std::string error;
    ASSERT_TRUE(loadScanNetScene(options, scene, &error)) << error;
    EXPECT_EQ(scene.label_source, LabelSource::REBUILT);
    EXPECT_DOUBLE_EQ(scene.rebuilt_vs_labels_ply, -1.0);
    const std::vector<uint16_t> nyu = {5, 5, 1, 1, 40, 0};
    const std::vector<int32_t> inst = {0, 0, 3, 3, 1, -1};
    EXPECT_EQ(scene.vertex_nyu40, nyu);
    EXPECT_EQ(scene.vertex_instance, inst);

    options.label_source = LabelSource::LABELS_PLY;
    EXPECT_FALSE(loadScanNetScene(options, scene, &error));
    options.label_source = LabelSource::AUTO;
    options.scan = "sceneT_77";
    EXPECT_FALSE(loadScanNetScene(options, scene, &error));
}

TEST(HelixSimScene, ReportsDisagreementWithLabelsPly) {
    TempDir tmp;
    ASSERT_FALSE(tmp.path.empty());
    writeFakeScan(tmp.path, "sceneT_00", true, 7);  // labels.ply says vertex 0 is nyu40 7
    SceneLoadOptions options;
    options.scannet_root = tmp.path;
    options.scan = "sceneT_00";
    Scene scene;
    std::string error;
    ASSERT_TRUE(loadScanNetScene(options, scene, &error)) << error;
    EXPECT_NEAR(scene.rebuilt_vs_labels_ply, 5.0 / 6.0, 1e-12);
    EXPECT_EQ(scene.label_source, LabelSource::LABELS_PLY);
    EXPECT_EQ(scene.vertex_nyu40[0], 7);
    EXPECT_EQ(scene.vertex_sun37[0], 6);

    options.label_source = LabelSource::REBUILT;
    ASSERT_TRUE(loadScanNetScene(options, scene, &error)) << error;
    EXPECT_EQ(scene.label_source, LabelSource::REBUILT);
    EXPECT_EQ(scene.vertex_nyu40[0], 5);
    EXPECT_NEAR(scene.rebuilt_vs_labels_ply, 5.0 / 6.0, 1e-12);
}

// =============================================================================
// BVH
// =============================================================================

TEST(HelixSimBvh, SingleTriangleAnalytic) {
    const Vertices vertices = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
    const Faces faces = {{0, 1, 2}};
    Bvh bvh;
    bvh.build(vertices, faces);
    EXPECT_EQ(bvh.numTriangles(), 1u);
    EXPECT_TRUE(bvh.triangleNormal(0).isApprox(Eigen::Vector3d::UnitZ()));

    // From above, against the normal: front face.
    RayHit hit = bvh.closestHit({0.25, 0.5, 2.0}, {0.0, 0.0, -1.0});
    ASSERT_TRUE(hit.valid());
    EXPECT_EQ(hit.tri, 0);
    EXPECT_DOUBLE_EQ(hit.t, 2.0);
    EXPECT_DOUBLE_EQ(hit.u, 0.25);
    EXPECT_DOUBLE_EQ(hit.v, 0.5);
    EXPECT_FALSE(hit.backface);

    // From below: back face.
    hit = bvh.closestHit({0.25, 0.5, -3.0}, {0.0, 0.0, 1.0});
    ASSERT_TRUE(hit.valid());
    EXPECT_DOUBLE_EQ(hit.t, 3.0);
    EXPECT_TRUE(hit.backface);

    // Oblique ray: the hit point equals the barycentric combination.
    const Eigen::Vector3d o(1.0, 1.0, 1.0);
    const Eigen::Vector3d d = (Eigen::Vector3d(0.2, 0.3, 0.0) - o).normalized();
    hit = bvh.closestHit(o, d);
    ASSERT_TRUE(hit.valid());
    const Eigen::Vector3d p = o + hit.t * d;
    EXPECT_NEAR(p.x(), hit.u, 1e-12);
    EXPECT_NEAR(p.y(), hit.v, 1e-12);
    EXPECT_NEAR(p.z(), 0.0, 1e-12);
    EXPECT_NEAR(hit.t, (Eigen::Vector3d(0.2, 0.3, 0.0) - o).norm(), 1e-12);

    // t_max is inclusive, t_min exclusive.
    EXPECT_TRUE(bvh.closestHit({0.25, 0.5, 2.0}, {0.0, 0.0, -1.0}, 2.0).valid());
    EXPECT_FALSE(bvh.closestHit({0.25, 0.5, 2.0}, {0.0, 0.0, -1.0}, 1.999).valid());
    EXPECT_FALSE(bvh.closestHit({0.25, 0.5, 2.0}, {0.0, 0.0, -1.0}, 10.0, 2.0).valid());
    EXPECT_TRUE(std::isinf(bvh.closestHit({0.25, 0.5, 2.0}, {0.0, 0.0, -1.0}, 1.0).t));

    // Misses: outside the triangle, pointing away, parallel.
    EXPECT_FALSE(bvh.closestHit({0.8, 0.8, 2.0}, {0.0, 0.0, -1.0}).valid());
    EXPECT_FALSE(bvh.closestHit({0.25, 0.5, 2.0}, {0.0, 0.0, 1.0}).valid());
    EXPECT_FALSE(bvh.closestHit({-1.0, 0.5, 0.0}, {1.0, 0.0, 0.0}).valid());

    // A non-unit direction scales t.
    hit = bvh.closestHit({0.25, 0.5, 2.0}, {0.0, 0.0, -4.0});
    ASSERT_TRUE(hit.valid());
    EXPECT_DOUBLE_EQ(hit.t, 0.5);

    EXPECT_TRUE(bvh.occluded({0.25, 0.5, 2.0}, {0.0, 0.0, -1.0}, 2.5));
    EXPECT_FALSE(bvh.occluded({0.25, 0.5, 2.0}, {0.0, 0.0, -1.0}, 1.5));
}

TEST(HelixSimBvh, EmptyAndDegenerate) {
    Bvh empty;
    empty.build({}, {});
    EXPECT_TRUE(empty.empty());
    EXPECT_FALSE(empty.closestHit({0, 0, 0}, {1, 0, 0}).valid());
    EXPECT_FALSE(empty.occluded({0, 0, 0}, {1, 0, 0}, 10.0));
    EXPECT_FALSE(empty.bruteForceClosestHit({0, 0, 0}, {1, 0, 0}).valid());

    // A zero-area triangle is never hit; the real one behind it is.
    const Vertices vertices = {{0.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 1.0f}, {2.0f, 2.0f, 1.0f},
                               {-5.0f, -5.0f, 0.0f}, {5.0f, -5.0f, 0.0f}, {0.0f, 5.0f, 0.0f}};
    const Faces faces = {{0, 1, 2}, {3, 4, 5}};
    Bvh bvh;
    bvh.build(vertices, faces);
    const RayHit hit = bvh.closestHit({1.0, 1.0, 3.0}, {0.0, 0.0, -1.0});
    ASSERT_TRUE(hit.valid());
    EXPECT_EQ(hit.tri, 1);
    EXPECT_DOUBLE_EQ(hit.t, 3.0);
    EXPECT_TRUE(bvh.triangleNormal(0).isZero());
}

TEST(HelixSimBvh, RandomSoupsMatchBruteForce) {
    const int counts[] = {1, 2, 7, 64, 500, 4000};
    long long total_rays = 0;
    long long total_hits = 0;
    for (int c = 0; c < 6; ++c) {
        Vertices vertices;
        Faces faces;
        makeSoup(100u + static_cast<unsigned>(c), counts[c], 4.0, vertices, faces);
        Bvh bvh;
        bvh.build(vertices, faces);
        ASSERT_EQ(bvh.numTriangles(), static_cast<std::size_t>(counts[c]));

        std::mt19937 rng(7u + static_cast<unsigned>(c));
        std::uniform_real_distribution<double> pos(-6.0, 6.0);
        std::uniform_real_distribution<double> unit(-1.0, 1.0);
        std::uniform_real_distribution<double> range(0.5, 12.0);
        const int num_rays = 1500;
        for (int r = 0; r < num_rays; ++r) {
            const Eigen::Vector3d o(pos(rng), pos(rng), pos(rng));
            Eigen::Vector3d d(unit(rng), unit(rng), unit(rng));
            if (r % 10 == 0) {
                // Axis-aligned direction: two zero components.
                d = Eigen::Vector3d::Zero();
                d[r % 3] = (r % 20 == 0) ? 1.0 : -1.0;
            } else if (r % 10 == 1) {
                d[r % 3] = 0.0;  // one zero component
            }
            if (d.norm() < 1e-3) {
                d = Eigen::Vector3d::UnitX();
            }
            d.normalize();
            const double t_max =
                (r % 3 == 0) ? range(rng) : std::numeric_limits<double>::infinity();

            const RayHit hit = bvh.closestHit(o, d, t_max);
            const RayHit brute = bvh.bruteForceClosestHit(o, d, t_max);
            const RefHit ref = referenceHit(vertices, faces, o, d, t_max);
            ++total_rays;

            // Same code path for the triangle test: exact agreement.
            ASSERT_EQ(hit.tri, brute.tri) << "soup " << c << " ray " << r;
            ASSERT_EQ(hit.t, brute.t);
            ASSERT_EQ(hit.u, brute.u);
            ASSERT_EQ(hit.v, brute.v);
            ASSERT_EQ(hit.backface, brute.backface);

            // Independent formula on the original mesh.
            ASSERT_EQ(hit.valid(), ref.tri >= 0) << "soup " << c << " ray " << r;
            EXPECT_EQ(bvh.occluded(o, d, t_max), hit.valid());
            if (hit.valid()) {
                ++total_hits;
                ASSERT_NEAR(hit.t, ref.t, 1e-9);
                if (ref.second_t - ref.t > 1e-9) {
                    ASSERT_EQ(hit.tri, ref.tri);
                }
                ASSERT_LE(hit.t, t_max);
                // Barycentrics reproduce the hit point.
                const auto& f = faces[hit.tri];
                const Eigen::Vector3d p =
                    (1.0 - hit.u - hit.v) * vertices[f[0]].cast<double>() +
                    hit.u * vertices[f[1]].cast<double>() + hit.v * vertices[f[2]].cast<double>();
                ASSERT_LT((p - (o + hit.t * d)).norm(), 1e-9);
                const Eigen::Vector3d normal = bvh.triangleNormal(hit.tri);
                ASSERT_EQ(hit.backface, normal.dot(d) > 0.0);
            } else {
                ASSERT_TRUE(std::isinf(hit.t));
            }
        }
    }
    // The test is only meaningful if both outcomes occur often.
    EXPECT_GT(total_hits, total_rays / 20);
    EXPECT_GT(total_rays - total_hits, total_rays / 20);
}

TEST(HelixSimBvh, TraversalPrunesMostOfTheTree) {
    // Guards the slab test: a traversal that never rejects a node still gives
    // correct hits, only thousands of times slower.
    const int n = 128;
    Vertices vertices;
    Faces faces;
    for (int j = 0; j <= n; ++j) {
        for (int i = 0; i <= n; ++i) {
            vertices.emplace_back(0.05f * i - 3.2f, 0.05f * j - 3.2f, 0.0f);
        }
    }
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const int32_t a = j * (n + 1) + i;
            faces.push_back({a, a + 1, a + n + 2});
            faces.push_back({a, a + n + 2, a + n + 1});
        }
    }
    Bvh bvh;
    bvh.build(vertices, faces);
    ASSERT_EQ(bvh.numTriangles(), static_cast<std::size_t>(2 * n * n));
    EXPECT_LE(bvh.maxDepth(), 16);

    std::mt19937 rng(5u);
    std::uniform_real_distribution<double> pos(-3.0, 3.0);
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    BvhStats hit_stats, miss_stats;
    const int rays = 2000;
    for (int r = 0; r < rays; ++r) {
        const Eigen::Vector3d o(pos(rng), pos(rng), 1.2);
        // Downward rays hit the floor grid, upward rays hit nothing.
        Eigen::Vector3d down(unit(rng), unit(rng), -0.3 - std::fabs(unit(rng)));
        down.normalize();
        Eigen::Vector3d up(down.x(), down.y(), -down.z());
        const RayHit hit = bvh.closestHit(o, down, 1e9, 0.0, &hit_stats);
        const RayHit miss = bvh.closestHit(o, up, 1e9, 0.0, &miss_stats);
        ASSERT_FALSE(miss.valid());
        if (hit.valid()) {
            ASSERT_NEAR(hit.t, 1.2 / -down.z(), 1e-9);
        }
    }
    // 32768 triangles: a ray touches a few leaves, not the whole tree.
    EXPECT_LT(hit_stats.triangles_tested, 64LL * rays);
    EXPECT_LT(hit_stats.nodes_visited, 200LL * rays);
    EXPECT_GT(hit_stats.triangles_tested, 0);
    // A ray leaving the scene is rejected at the root.
    EXPECT_EQ(miss_stats.triangles_tested, 0);
    EXPECT_EQ(miss_stats.nodes_visited, rays);
}

TEST(HelixSimBvh, LeafSizeDoesNotChangeResults) {
    Vertices vertices;
    Faces faces;
    makeSoup(42u, 800, 3.0, vertices, faces);
    Bvh a, b, c;
    a.build(vertices, faces, 1);
    b.build(vertices, faces, 4);
    c.build(vertices, faces, 64);
    EXPECT_GT(a.numNodes(), b.numNodes());
    EXPECT_GT(b.numNodes(), c.numNodes());
    std::mt19937 rng(3u);
    std::uniform_real_distribution<double> pos(-4.0, 4.0);
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    for (int r = 0; r < 2000; ++r) {
        const Eigen::Vector3d o(pos(rng), pos(rng), pos(rng));
        Eigen::Vector3d d(unit(rng), unit(rng), unit(rng));
        if (d.norm() < 1e-3) {
            continue;
        }
        d.normalize();
        const RayHit ha = a.closestHit(o, d);
        const RayHit hb = b.closestHit(o, d);
        const RayHit hc = c.closestHit(o, d);
        ASSERT_EQ(ha.tri, hb.tri);
        ASSERT_EQ(ha.t, hb.t);
        ASSERT_EQ(hb.tri, hc.tri);
        ASSERT_EQ(hb.t, hc.t);
    }
}

TEST(HelixSimBvh, SharedEdgesDoNotLeak) {
    // Planar grid of 16 x 16 quads with spacing 0.25 (exact in binary), two
    // triangles per quad. Rays aimed exactly at vertices, edge midpoints and
    // quad centres (the shared diagonal) must all hit at t = 1.
    const int n = 16;
    const float h = 0.25f;
    Vertices vertices;
    Faces faces;
    for (int j = 0; j <= n; ++j) {
        for (int i = 0; i <= n; ++i) {
            vertices.emplace_back(i * h, j * h, 0.0f);
        }
    }
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const int32_t a = j * (n + 1) + i;
            const int32_t b = a + 1;
            const int32_t c = a + n + 1;
            const int32_t d = c + 1;
            faces.push_back({a, b, d});
            faces.push_back({a, d, c});
        }
    }
    Bvh bvh;
    bvh.build(vertices, faces);
    int rays = 0;
    for (int j = 0; j <= 2 * n; ++j) {
        for (int i = 0; i <= 2 * n; ++i) {
            const Eigen::Vector3d o(i * 0.125, j * 0.125, 1.0);
            const RayHit hit = bvh.closestHit(o, {0.0, 0.0, -1.0});
            ASSERT_TRUE(hit.valid()) << "leak at " << i << ", " << j;
            ASSERT_DOUBLE_EQ(hit.t, 1.0);
            const RayHit brute = bvh.bruteForceClosestHit(o, {0.0, 0.0, -1.0});
            ASSERT_EQ(hit.tri, brute.tri);
            ++rays;
        }
    }
    EXPECT_EQ(rays, (2 * n + 1) * (2 * n + 1));
    // Just outside the grid: miss.
    EXPECT_FALSE(bvh.closestHit({-0.001, 1.0, 1.0}, {0.0, 0.0, -1.0}).valid());
    EXPECT_FALSE(bvh.closestHit({1.0, n * h + 0.001, 1.0}, {0.0, 0.0, -1.0}).valid());
}

TEST(HelixSimBvh, EqualDepthResolvesToLowerTriangleId) {
    // Three coincident triangles: the lowest id wins whatever the tree shape.
    Vertices vertices;
    Faces faces;
    for (int k = 0; k < 3; ++k) {
        const int32_t base = static_cast<int32_t>(vertices.size());
        vertices.emplace_back(0.0f, 0.0f, 0.0f);
        vertices.emplace_back(2.0f, 0.0f, 0.0f);
        vertices.emplace_back(0.0f, 2.0f, 0.0f);
        faces.push_back({base, base + 1, base + 2});
    }
    for (int leaf = 1; leaf <= 4; ++leaf) {
        Bvh bvh;
        bvh.build(vertices, faces, leaf);
        const RayHit hit = bvh.closestHit({0.5, 0.5, 1.0}, {0.0, 0.0, -1.0});
        ASSERT_TRUE(hit.valid());
        EXPECT_EQ(hit.tri, 0) << "leaf size " << leaf;
    }
}

// =============================================================================
// Camera model
// =============================================================================

TEST(HelixSimCamera, ProtocolIntrinsics) {
    const CameraModel camera;
    EXPECT_EQ(camera.width, 212);
    EXPECT_EQ(camera.height, 120);
    EXPECT_DOUBLE_EQ(camera.hfov_deg, 87.0);
    EXPECT_DOUBLE_EQ(camera.vfov_deg, 58.0);
    EXPECT_DOUBLE_EQ(camera.range_min, 0.4);
    EXPECT_DOUBLE_EQ(camera.range_max, 4.5);
    EXPECT_DOUBLE_EQ(camera.mount_pitch_deg, 20.0);
    EXPECT_NEAR(camera.fx(), 106.0 / std::tan(43.5 * kDeg), 1e-12);
    EXPECT_NEAR(camera.fy(), 60.0 / std::tan(29.0 * kDeg), 1e-12);

    // Image borders are exactly the half fields of view.
    const Eigen::Vector3d left = camera.pixelRaySensor(0.0, camera.cy());
    const Eigen::Vector3d right = camera.pixelRaySensor(camera.width, camera.cy());
    const Eigen::Vector3d top = camera.pixelRaySensor(camera.cx(), 0.0);
    const Eigen::Vector3d bottom = camera.pixelRaySensor(camera.cx(), camera.height);
    EXPECT_NEAR(std::atan2(left.y(), left.x()), 43.5 * kDeg, 1e-12);    // +y = left
    EXPECT_NEAR(std::atan2(right.y(), right.x()), -43.5 * kDeg, 1e-12);
    EXPECT_NEAR(std::atan2(top.z(), top.x()), 29.0 * kDeg, 1e-12);      // +z = up
    EXPECT_NEAR(std::atan2(bottom.z(), bottom.x()), -29.0 * kDeg, 1e-12);
    EXPECT_TRUE(camera.pixelRaySensor(camera.cx(), camera.cy()).isApprox(Eigen::Vector3d::UnitX()));
}

TEST(HelixSimCamera, AllPixelRaysInsideFrustum) {
    const CameraModel camera;
    for (int j = 0; j < camera.height; ++j) {
        for (int i = 0; i < camera.width; ++i) {
            const Eigen::Vector3d d = camera.pixelRaySensor(i + 0.5, j + 0.5);
            ASSERT_NEAR(d.norm(), 1.0, 1e-12);
            ASSERT_GT(d.x(), 0.0);
            ASSERT_LT(std::fabs(std::atan2(d.y(), d.x())), 43.5 * kDeg);
            ASSERT_LT(std::fabs(std::atan2(d.z(), d.x())), 29.0 * kDeg);
        }
    }
}

TEST(HelixSimCamera, MountPitchTiltsBoresightDown) {
    CameraModel camera;
    const double c20 = std::cos(20.0 * kDeg);
    const double s20 = std::sin(20.0 * kDeg);

    Eigen::Isometry3d body = makeBodyPose(1.0, 2.0, 1.2, 0.0);
    Eigen::Vector3d boresight = camera.pixelRayWorld(body, camera.cx(), camera.cy());
    EXPECT_TRUE(boresight.isApprox(Eigen::Vector3d(c20, 0.0, -s20), 1e-12));

    body = makeBodyPose(1.0, 2.0, 1.2, 90.0 * kDeg);
    boresight = camera.pixelRayWorld(body, camera.cx(), camera.cy());
    EXPECT_TRUE(boresight.isApprox(Eigen::Vector3d(0.0, c20, -s20), 1e-12));
    // Body y (left) stays horizontal: the left image border is not lowered.
    const Eigen::Vector3d left = camera.pixelRayWorld(body, 0.0, camera.cy());
    const Eigen::Vector3d right = camera.pixelRayWorld(body, camera.width, camera.cy());
    EXPECT_NEAR(left.z(), right.z(), 1e-12);
    EXPECT_LT(left.x(), 0.0);  // facing +y, left is -x
    EXPECT_GT(right.x(), 0.0);

    camera.mount_pitch_deg = 0.0;
    boresight = camera.pixelRayWorld(makeBodyPose(0, 0, 0, 0), camera.cx(), camera.cy());
    EXPECT_TRUE(boresight.isApprox(Eigen::Vector3d::UnitX(), 1e-12));

    camera.mount_pitch_deg = 90.0;
    boresight = camera.pixelRayWorld(makeBodyPose(0, 0, 0, 0.3), camera.cx(), camera.cy());
    EXPECT_TRUE(boresight.isApprox(Eigen::Vector3d(0.0, 0.0, -1.0), 1e-12));

    // The top image row looks up for pitch 20 (29 deg half FOV > 20 deg).
    camera.mount_pitch_deg = 20.0;
    const Eigen::Vector3d top = camera.pixelRayWorld(makeBodyPose(0, 0, 0, 0), camera.cx(), 0.0);
    EXPECT_NEAR(std::asin(top.z()), 9.0 * kDeg, 1e-12);
}

TEST(HelixSimCamera, ProjectRoundTrip) {
    const CameraModel camera;
    std::mt19937 rng(11u);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    for (int k = 0; k < 2000; ++k) {
        const Eigen::Isometry3d body = makeBodyPose(4.0 * uni(rng) - 2.0, 4.0 * uni(rng) - 2.0,
                                                    0.5 + uni(rng), 2.0 * kPi * uni(rng));
        const double u = camera.width * uni(rng);
        const double v = camera.height * uni(rng);
        const double range = 0.4 + 4.0 * uni(rng);
        const Eigen::Vector3d point =
            body.translation() + range * camera.pixelRayWorld(body, u, v);
        double pu = 0.0, pv = 0.0, pr = 0.0;
        ASSERT_TRUE(camera.project(body, point, pu, pv, pr));
        ASSERT_NEAR(pu, u, 1e-9);
        ASSERT_NEAR(pv, v, 1e-9);
        ASSERT_NEAR(pr, range, 1e-12);
    }
    // Behind the sensor and outside the image.
    const Eigen::Isometry3d body = makeBodyPose(0, 0, 1.2, 0);
    double u, v, r;
    EXPECT_FALSE(camera.project(body, Eigen::Vector3d(-1.0, 0.0, 1.2), u, v, r));
    EXPECT_FALSE(camera.project(body, Eigen::Vector3d(1.0, 5.0, 1.2), u, v, r));
    EXPECT_FALSE(camera.project(body, Eigen::Vector3d(1.0, 0.0, 5.0), u, v, r));
}

// =============================================================================
// Renderer
// =============================================================================

TEST(HelixSimRender, ClosedRoomRoundTrip) {
    // Farthest corner from the camera is 4.1 m away: every ray returns.
    const Scene scene = makeRoom({-3.0f, -2.5f, 0.0f}, {3.0f, 2.5f, 2.5f});
    Bvh bvh;
    bvh.build(scene.vertices, scene.faces);
    const CameraModel camera;
    const Renderer renderer(scene, bvh, camera);
    RenderedFrame frame;
    const double yaws[] = {0.0, 0.7, 2.0, -2.6};
    for (double yaw : yaws) {
        const Eigen::Isometry3d body = makeBodyPose(0.2, -0.1, 1.2, yaw);
        renderer.render(body, noiseFree(), frame);
        const int n = camera.numPixels();
        ASSERT_EQ(frame.numPixels(), n);
        EXPECT_EQ(frame.num_hits, n);
        EXPECT_EQ(frame.num_in_range, n);
        EXPECT_EQ(frame.num_backface, 0);
        EXPECT_EQ(static_cast<int>(frame.returns.size()), n);
        EXPECT_TRUE(frame.free_rays.empty());
        EXPECT_TRUE(frame.origin.isApprox(body.translation()));

        for (int j = 0; j < camera.height; ++j) {
            for (int i = 0; i < camera.width; ++i) {
                const int p = j * camera.width + i;
                ASSERT_EQ(frame.status[p], PixelStatus::RETURN);
                ASSERT_EQ(frame.returns[p], p);
                const Eigen::Vector3d point = frame.point_true[p].cast<double>();
                // The hit point re-projects into its own pixel.
                double u = 0.0, v = 0.0, range = 0.0;
                ASSERT_TRUE(camera.project(body, point, u, v, range));
                ASSERT_NEAR(u, i + 0.5, 1e-3);
                ASSERT_NEAR(v, j + 0.5, 1e-3);
                ASSERT_NEAR(range, frame.range_true[p], 1e-5);
                // Depth is the boresight component of the range.
                const Eigen::Vector3d ray_sensor = camera.pixelRaySensor(i + 0.5, j + 0.5);
                ASSERT_NEAR(frame.depth_true[p], frame.range_true[p] * ray_sensor.x(), 1e-5);
                ASSERT_NEAR((frame.sensor_rotation.transpose() * (point - frame.origin)).x(),
                            frame.depth_true[p], 1e-5);
                // The point lies on the plane of the face it reports, and
                // carries that face's label and instance.
                ASSERT_GE(frame.triangle[p], 0);
                const int quad = frame.triangle[p] / 2;
                ASSERT_NEAR(roomPlaneResidual(quad, point), 0.0, 1e-5);
                ASSERT_EQ(frame.label[p], kRoomLabels[quad]);
                ASSERT_EQ(frame.instance[p], quad);
                ASSERT_EQ(frame.backface[p], 0);
                // Noise-free measurement equals the truth.
                ASSERT_EQ(frame.range_noisy[p], frame.range_true[p]);
                ASSERT_EQ(frame.point_noisy[p], frame.point_true[p]);
                ASSERT_NEAR(frame.direction[p].norm(), 1.0f, 1e-6f);
            }
        }
    }
}

TEST(HelixSimRender, IncidenceCosineAndBackface) {
    const CameraModel camera;
    RenderedFrame frame;
    const Eigen::Isometry3d body = makeBodyPose(0.0, 0.0, 1.2, 0.3);

    const Scene inward = makeRoom({-3.0f, -2.5f, 0.0f}, {3.0f, 2.5f, 2.5f}, true);
    Bvh bvh_in;
    bvh_in.build(inward.vertices, inward.faces);
    Renderer(inward, bvh_in, camera).render(body, noiseFree(), frame);
    for (int p = 0; p < camera.numPixels(); ++p) {
        const Eigen::Vector3d d = frame.direction[p].cast<double>();
        const Eigen::Vector3d point = frame.point_true[p].cast<double>();
        // Expected |cos| from the axis the reported face is normal to.
        const int quad = frame.triangle[p] / 2;
        ASSERT_NEAR(roomPlaneResidual(quad, point), 0.0, 1e-5);
        const double expected = std::fabs(d[kRoomNormalAxis[quad]]);
        ASSERT_NEAR(frame.cos_incidence[p], expected, 1e-5);
    }

    // Flipped winding: every face is seen from behind.
    const Scene outward = makeRoom({-3.0f, -2.5f, 0.0f}, {3.0f, 2.5f, 2.5f}, false);
    Bvh bvh_out;
    bvh_out.build(outward.vertices, outward.faces);
    RenderedFrame flipped;
    Renderer(outward, bvh_out, camera).render(body, noiseFree(), flipped);
    EXPECT_EQ(flipped.num_backface, camera.numPixels());
    for (int p = 0; p < camera.numPixels(); ++p) {
        ASSERT_EQ(flipped.backface[p], 1);
        ASSERT_EQ(flipped.range_true[p], frame.range_true[p]);
    }
}

TEST(HelixSimRender, LabelOfDominantVertex) {
    // One large triangle facing the camera, three different vertex labels.
    Scene scene;
    scene.vertices = {{2.0f, -3.0f, -2.0f}, {2.0f, 3.0f, -2.0f}, {2.0f, 0.0f, 4.0f}};
    scene.faces = {{0, 2, 1}};  // normal -x, towards the camera
    scene.vertex_sun37 = {4, 6, 7};
    scene.vertex_instance = {11, 12, 13};
    scene.computeBounds();
    Bvh bvh;
    bvh.build(scene.vertices, scene.faces);
    CameraModel camera;
    camera.mount_pitch_deg = 0.0;
    const Renderer renderer(scene, bvh, camera);
    RenderedFrame frame;
    renderer.render(makeBodyPose(0.0, 0.0, 0.5, 0.0), noiseFree(), frame);
    int seen[3] = {0, 0, 0};
    for (int p = 0; p < camera.numPixels(); ++p) {
        if (frame.triangle[p] < 0) {
            continue;
        }
        // Recompute the weights from the hit point (2-D problem in the y-z plane).
        const Eigen::Vector3d q = frame.point_true[p].cast<double>();
        const Eigen::Vector3d a = scene.vertices[0].cast<double>();
        const Eigen::Vector3d b = scene.vertices[1].cast<double>();
        const Eigen::Vector3d c = scene.vertices[2].cast<double>();
        const double area = (b - a).cross(c - a).norm();
        const double w[3] = {(b - q).cross(c - q).norm() / area, (c - q).cross(a - q).norm() / area,
                             (a - q).cross(b - q).norm() / area};
        int k = 0;
        if (w[1] > w[k]) k = 1;
        if (w[2] > w[k]) k = 2;
        const double second = std::max(std::min(w[0], w[1]), std::min(std::max(w[0], w[1]), w[2]));
        if (w[k] - second < 1e-4) {
            continue;  // too close to a tie to recompute from float points
        }
        ASSERT_EQ(frame.vertex[p], k);
        ASSERT_EQ(frame.label[p], scene.vertex_sun37[k]);
        ASSERT_EQ(frame.instance[p], scene.vertex_instance[k]);
        // bary_u / bary_v belong to the face's 2nd / 3rd vertex: {0, 2, 1}.
        ASSERT_NEAR(frame.bary_u[p], w[2], 1e-4);
        ASSERT_NEAR(frame.bary_v[p], w[1], 1e-4);
        ++seen[k];
    }
    EXPECT_GT(seen[0], 100);
    EXPECT_GT(seen[1], 100);
    EXPECT_GT(seen[2], 100);
}

TEST(HelixSimRender, NoReturnRaysAreListedSeparately) {
    // Open scene: only a floor. Rays above the horizon hit nothing; rays that
    // reach the floor beyond 4.5 m have a surface but no return.
    const Scene scene = makeFloor(50.0f);
    Bvh bvh;
    bvh.build(scene.vertices, scene.faces);
    const CameraModel camera;
    const Renderer renderer(scene, bvh, camera);
    RenderedFrame frame;
    renderer.render(makeBodyPose(0.0, 0.0, 1.2, 1.0), noiseFree(), frame);

    int misses = 0, beyond = 0, valid = 0;
    std::vector<int32_t> expected_free, expected_returns;
    for (int p = 0; p < camera.numPixels(); ++p) {
        const bool hit = frame.triangle[p] >= 0;
        if (!hit) {
            ASSERT_TRUE(std::isinf(frame.range_true[p]));
            // Up, or so shallow that it passes the edge of the 50 m floor.
            ASSERT_GT(frame.direction[p].z(), -1.2f / 50.0f);
            ++misses;
        } else {
            // Analytic range to the plane z = 0 from height 1.2.
            ASSERT_NEAR(frame.range_true[p], 1.2 / -frame.direction[p].z(),
                        2e-5 * frame.range_true[p]);
        }
        if (!hit || frame.range_true[p] > 4.5f) {
            ASSERT_EQ(frame.status[p], PixelStatus::NO_RETURN);
            ASSERT_EQ(frame.in_range[p], 0);
            ASSERT_TRUE(std::isnan(frame.range_noisy[p]));
            expected_free.push_back(p);
            beyond += hit ? 1 : 0;
        } else {
            ASSERT_EQ(frame.status[p], PixelStatus::RETURN);
            ASSERT_EQ(frame.in_range[p], 1);
            ASSERT_EQ(frame.label[p], 1);
            ASSERT_EQ(frame.instance[p], 7);
            expected_returns.push_back(p);
            ++valid;
        }
    }
    EXPECT_EQ(frame.free_rays, expected_free);
    EXPECT_EQ(frame.returns, expected_returns);
    EXPECT_EQ(frame.num_in_range, valid);
    EXPECT_EQ(frame.num_hits, valid + beyond);
    EXPECT_GT(misses, 1000);
    EXPECT_GT(beyond, 1000);
    EXPECT_GT(valid, 1000);

    // Tracing only to range_max gives the same returns and free rays.
    RenderOptions limited = noiseFree();
    limited.max_trace_range = camera.range_max;
    RenderedFrame short_frame;
    renderer.render(makeBodyPose(0.0, 0.0, 1.2, 1.0), limited, short_frame);
    EXPECT_EQ(short_frame.returns, frame.returns);
    EXPECT_EQ(short_frame.free_rays, frame.free_rays);
    EXPECT_EQ(short_frame.num_hits, valid);
    for (int32_t p : frame.returns) {
        ASSERT_EQ(short_frame.range_true[p], frame.range_true[p]);
    }
}

TEST(HelixSimRender, TooCloseIsNeitherReturnNorFree) {
    const Scene scene = makeFloor(50.0f);
    Bvh bvh;
    bvh.build(scene.vertices, scene.faces);
    CameraModel camera;
    camera.mount_pitch_deg = 90.0;  // straight down from 0.3 m
    const Renderer renderer(scene, bvh, camera);
    RenderedFrame frame;
    renderer.render(makeBodyPose(0.0, 0.0, 0.3, 0.0), noiseFree(), frame);
    int too_close = 0;
    for (int p = 0; p < camera.numPixels(); ++p) {
        ASSERT_GE(frame.triangle[p], 0);
        if (frame.range_true[p] < 0.4f) {
            ASSERT_EQ(frame.status[p], PixelStatus::TOO_CLOSE);
            ASSERT_EQ(frame.in_range[p], 0);
            ++too_close;
        } else {
            ASSERT_EQ(frame.status[p], PixelStatus::RETURN);
        }
    }
    EXPECT_GT(too_close, 1000);
    EXPECT_EQ(frame.num_too_close, too_close);
    EXPECT_TRUE(frame.free_rays.empty());
    EXPECT_EQ(static_cast<int>(frame.returns.size()), camera.numPixels() - too_close);
}

// =============================================================================
// Depth noise
// =============================================================================

TEST(HelixSimNoise, HashIsAPureFunctionOfTheKey) {
    const NoiseKey a{5, 3, 1};
    const NoiseKey b{5, 3, 1};
    double sum = 0.0;
    for (uint64_t p = 0; p < 20000; ++p) {
        const double u = hashUniform(a, p, 0);
        ASSERT_GT(u, 0.0);
        ASSERT_LT(u, 1.0);
        ASSERT_EQ(u, hashUniform(b, p, 0));
        ASSERT_EQ(hashNormal(a, p), hashNormal(b, p));
        sum += u;
    }
    EXPECT_NEAR(sum / 20000.0, 0.5, 0.01);
    EXPECT_NE(hashUniform(a, 0, 0), hashUniform(a, 0, 1));
    EXPECT_NE(hashUniform(a, 0, 0), hashUniform(a, 1, 0));
    EXPECT_NE(hashUniform(NoiseKey{5, 3, 1}, 0, 0), hashUniform(NoiseKey{6, 3, 1}, 0, 0));
    EXPECT_NE(hashUniform(NoiseKey{5, 3, 1}, 0, 0), hashUniform(NoiseKey{5, 4, 1}, 0, 0));
    EXPECT_NE(hashUniform(NoiseKey{5, 3, 1}, 0, 0), hashUniform(NoiseKey{5, 3, 2}, 0, 0));
    // (step, frame) are not interchangeable.
    EXPECT_NE(hashUniform(NoiseKey{5, 1, 2}, 0, 0), hashUniform(NoiseKey{5, 2, 1}, 0, 0));
}

TEST(HelixSimNoise, DefaultModelIsTheProtocol) {
    const DepthNoiseModel noise;
    EXPECT_TRUE(noise.enabled);
    EXPECT_DOUBLE_EQ(noise.sigma(0.0), 0.002);
    EXPECT_DOUBLE_EQ(noise.sigma(1.0), 0.007);
    EXPECT_DOUBLE_EQ(noise.sigma(2.0), 0.022);
    EXPECT_DOUBLE_EQ(noise.dropout_probability, 0.01);
    EXPECT_DOUBLE_EQ(noise.max_incidence_deg, 75.0);
}

TEST(HelixSimNoise, EqualSeedsGiveIdenticalFrames) {
    const Scene scene = makeRoom({-3.0f, -2.5f, 0.0f}, {3.0f, 2.5f, 2.5f});
    Bvh bvh;
    bvh.build(scene.vertices, scene.faces);
    const CameraModel camera;
    const Renderer renderer(scene, bvh, camera);
    const Eigen::Isometry3d body = makeBodyPose(0.4, 0.3, 1.2, 0.9);
    const std::size_t n = static_cast<std::size_t>(camera.numPixels());

    RenderOptions options;
    options.key = NoiseKey{123, 4, 2};
    RenderedFrame a, b;
    renderer.render(body, options, a);
    renderer.render(body, options, b);
    ASSERT_EQ(a.returns, b.returns);
    ASSERT_EQ(a.free_rays, b.free_rays);
    ASSERT_EQ(a.status, b.status);
    // Byte-identical measurement (NaN patterns included).
    ASSERT_EQ(std::memcmp(a.range_noisy.data(), b.range_noisy.data(), n * sizeof(float)), 0);
    ASSERT_EQ(std::memcmp(a.point_noisy.data(), b.point_noisy.data(), n * 3 * sizeof(float)), 0);
    EXPECT_EQ(a.num_dropout_random, b.num_dropout_random);

    // A different seed, step or frame index changes the noise but not the truth.
    const NoiseKey others[] = {NoiseKey{124, 4, 2}, NoiseKey{123, 5, 2}, NoiseKey{123, 4, 3}};
    for (const NoiseKey& key : others) {
        RenderOptions other = options;
        other.key = key;
        RenderedFrame c;
        renderer.render(body, other, c);
        ASSERT_EQ(std::memcmp(a.range_true.data(), c.range_true.data(), n * sizeof(float)), 0);
        ASSERT_EQ(a.triangle, c.triangle);
        ASSERT_EQ(a.label, c.label);
        ASSERT_EQ(a.in_range, c.in_range);
        std::size_t common = 0, different = 0;
        for (std::size_t p = 0; p < n; ++p) {
            if (a.status[p] == PixelStatus::RETURN && c.status[p] == PixelStatus::RETURN) {
                ++common;
                different += a.range_noisy[p] != c.range_noisy[p] ? 1U : 0U;
            }
        }
        EXPECT_GT(common, n / 2);
        EXPECT_GT(different, common * 99 / 100);
        EXPECT_NE(a.status, c.status);  // the random dropout pattern moves
    }
}

TEST(HelixSimNoise, StatisticsMatchTheModel) {
    const Scene scene = makeRoom({-3.0f, -2.5f, 0.0f}, {3.0f, 2.5f, 2.5f});
    Bvh bvh;
    bvh.build(scene.vertices, scene.faces);
    const CameraModel camera;
    const Renderer renderer(scene, bvh, camera);
    const DepthNoiseModel noise;
    const double cos_limit = std::cos(75.0 * kDeg);

    long long eligible = 0, dropped = 0, returned = 0;
    double sum = 0.0, sum_sq = 0.0;
    for (int step = 0; step < 8; ++step) {
        const Eigen::Isometry3d body = makeBodyPose(0.3 * step - 1.0, 0.2, 1.2, 0.8 * step);
        RenderOptions options;
        options.key = NoiseKey{2026, step, 0};
        RenderedFrame frame;
        renderer.render(body, options, frame);
        for (int p = 0; p < camera.numPixels(); ++p) {
            if (!frame.in_range[p]) {
                ASSERT_EQ(frame.status[p], PixelStatus::NO_RETURN);  // corner beyond 4.5 m
                continue;
            }
            const bool grazing = frame.cos_incidence[p] < cos_limit;
            if (grazing) {
                ASSERT_EQ(frame.status[p], PixelStatus::DROPOUT_INCIDENCE);
                continue;
            }
            ASSERT_NE(frame.status[p], PixelStatus::DROPOUT_INCIDENCE);
            ++eligible;
            if (frame.status[p] == PixelStatus::DROPOUT_RANDOM) {
                ASSERT_TRUE(std::isnan(frame.range_noisy[p]));
                ++dropped;
                continue;
            }
            if (frame.status[p] == PixelStatus::NOISE_OUT_OF_RANGE) {
                ASSERT_GT(frame.range_true[p], 4.0f);
                continue;
            }
            ASSERT_EQ(frame.status[p], PixelStatus::RETURN);
            ++returned;
            // The noise acts on the depth (boresight component), along the ray.
            const double cos_boresight =
                static_cast<double>(frame.depth_true[p]) / frame.range_true[p];
            const double depth_noisy = frame.range_noisy[p] * cos_boresight;
            const double z = (depth_noisy - frame.depth_true[p]) / noise.sigma(frame.depth_true[p]);
            sum += z;
            sum_sq += z * z;
            const Eigen::Vector3d expected =
                frame.origin + static_cast<double>(frame.range_noisy[p]) *
                                   frame.direction[p].cast<double>();
            ASSERT_LT((frame.point_noisy[p].cast<double>() - expected).norm(), 1e-5);
        }
        EXPECT_EQ(frame.num_dropout_incidence + frame.num_dropout_random +
                      static_cast<int>(frame.returns.size()) + frame.num_noise_out_of_range,
                  frame.num_in_range);
    }
    ASSERT_GT(returned, 100000);
    const double mean = sum / returned;
    const double stddev = std::sqrt(sum_sq / returned - mean * mean);
    EXPECT_NEAR(mean, 0.0, 0.02);
    EXPECT_NEAR(stddev, 1.0, 0.02);
    EXPECT_NEAR(static_cast<double>(dropped) / eligible, 0.01, 0.002);
}

TEST(HelixSimNoise, GrazingIncidenceIsDropped) {
    // Floor seen from 0.3 m with a level camera: far floor pixels graze.
    const Scene scene = makeFloor(50.0f);
    Bvh bvh;
    bvh.build(scene.vertices, scene.faces);
    CameraModel camera;
    camera.mount_pitch_deg = 0.0;
    const Renderer renderer(scene, bvh, camera);
    RenderOptions options;
    options.noise.dropout_probability = 0.0;
    options.noise.sigma_base = 0.0;
    options.noise.sigma_quadratic = 0.0;
    RenderedFrame frame;
    renderer.render(makeBodyPose(0.0, 0.0, 0.3, 0.0), options, frame);
    const double cos_limit = std::cos(75.0 * kDeg);
    int grazing = 0, kept = 0;
    for (int p = 0; p < camera.numPixels(); ++p) {
        if (!frame.in_range[p]) {
            continue;
        }
        // For a horizontal floor the incidence cosine is |dz|.
        ASSERT_NEAR(frame.cos_incidence[p], std::fabs(frame.direction[p].z()), 1e-6);
        if (frame.cos_incidence[p] < cos_limit) {
            ASSERT_EQ(frame.status[p], PixelStatus::DROPOUT_INCIDENCE);
            ++grazing;
        } else {
            ASSERT_EQ(frame.status[p], PixelStatus::RETURN);
            ASSERT_NEAR(frame.range_noisy[p], frame.range_true[p], 1e-6);
            ++kept;
        }
    }
    EXPECT_GT(grazing, 500);
    EXPECT_GT(kept, 500);
    EXPECT_EQ(frame.num_dropout_incidence, grazing);
    EXPECT_EQ(frame.num_dropout_random, 0);
}

// =============================================================================
// Binary grid operations
// =============================================================================

namespace {

/// All-navigable grid with 1 m cells, cell (i, j) centred on (i + 0.5, j + 0.5).
NavGrid makeUnitGrid(int nx, int ny) {
    NavGrid grid;
    grid.resolution = 1.0;
    grid.resize(nx, ny);
    std::fill(grid.navigable.begin(), grid.navigable.end(), static_cast<uint8_t>(1));
    return grid;
}

void block(NavGrid& grid, int i, int j) { grid.navigable[grid.index(i, j)] = 0; }

/// Append a vertical quad at x = const to a scene (label wall).
void addWallAtX(Scene& scene, float x, float y0, float y1, float z0, float z1) {
    const int32_t base = static_cast<int32_t>(scene.vertices.size());
    scene.vertices.push_back({x, y0, z0});
    scene.vertices.push_back({x, y1, z0});
    scene.vertices.push_back({x, y1, z1});
    scene.vertices.push_back({x, y0, z1});
    for (int k = 0; k < 4; ++k) {
        scene.vertex_sun37.push_back(0);
        scene.vertex_nyu40.push_back(1);
        scene.vertex_instance.push_back(99);
        scene.colors.push_back({10, 10, 10});
    }
    scene.faces.push_back({base, base + 1, base + 2});
    scene.faces.push_back({base, base + 2, base + 3});
    scene.computeBounds();
}

Scene makeProtocolRoom() {
    return makeRoom(Eigen::Vector3f(-3.0f, -2.5f, 0.0f), Eigen::Vector3f(3.0f, 2.5f, 2.5f));
}

}  // namespace

TEST(HelixSimGrid, DistanceTransformMatchesBruteForce) {
    std::mt19937 rng(7);
    for (int trial = 0; trial < 5; ++trial) {
        const int nx = 37;
        const int ny = 23;
        Mask mask(nx * ny, 0);
        for (auto& m : mask) {
            m = (rng() % 40 == 0) ? 1 : 0;
        }
        mask[5] = 1;
        const std::vector<float> d = distanceTransform(mask, nx, ny);
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                double best = 1e30;
                for (int q = 0; q < ny; ++q) {
                    for (int p = 0; p < nx; ++p) {
                        if (mask[q * nx + p] != 0) {
                            best = std::min(best, std::hypot(double(p - i), double(q - j)));
                        }
                    }
                }
                ASSERT_NEAR(d[j * nx + i], best, 1e-4) << "trial " << trial << " cell " << i << "," << j;
            }
        }
    }
    const std::vector<float> none = distanceTransform(Mask(12, 0), 4, 3);
    for (float v : none) {
        EXPECT_EQ(v, kNoObstacleDistance);
    }
}

TEST(HelixSimGrid, ClosingAndHoleFilling) {
    const int nx = 20;
    const int ny = 12;
    Mask mask(nx * ny, 0);
    // Two blocks separated by a 2-cell gap, and a ring with a hole.
    for (int j = 3; j < 9; ++j) {
        for (int i = 2; i < 6; ++i) mask[j * nx + i] = 1;
        for (int i = 8; i < 12; ++i) mask[j * nx + i] = 1;
    }
    const Mask closed = binaryClose4(mask, nx, ny, 2);
    EXPECT_EQ(closed[5 * nx + 6], 1);  // the gap is bridged
    EXPECT_EQ(closed[5 * nx + 7], 1);
    EXPECT_EQ(closed[5 * nx + 14], 0);  // nothing grows outwards
    EXPECT_EQ(closed[1 * nx + 3], 0);
    for (int c = 0; c < nx * ny; ++c) {
        if (mask[c] != 0) {
            EXPECT_EQ(closed[c], 1);  // closing never removes a cell here
        }
    }
    // Dilation then erosion counts.
    Mask one(nx * ny, 0);
    one[6 * nx + 10] = 1;
    int count = 0;
    for (uint8_t m : binaryDilate4(one, nx, ny, 2)) count += m;
    EXPECT_EQ(count, 13);  // diamond of radius 2
    count = 0;
    for (uint8_t m : binaryErode4(binaryDilate4(one, nx, ny, 2), nx, ny, 2)) count += m;
    EXPECT_EQ(count, 1);

    Mask ring(nx * ny, 0);
    for (int j = 2; j < 9; ++j) {
        for (int i = 3; i < 10; ++i) {
            const bool edge = j == 2 || j == 8 || i == 3 || i == 9;
            ring[j * nx + i] = edge ? 1 : 0;
        }
    }
    ring[2 * nx + 15] = 1;  // isolated cell stays, nothing else appears
    const Mask filled = fillHoles4(ring, nx, ny);
    count = 0;
    for (uint8_t m : filled) count += m;
    EXPECT_EQ(count, 7 * 7 + 1);
    EXPECT_EQ(filled[5 * nx + 6], 1);
    // An opening in the ring leaves the hole open.
    ring[2 * nx + 6] = 0;
    count = 0;
    for (uint8_t m : fillHoles4(ring, nx, ny)) count += m;
    EXPECT_EQ(count, 24 - 1 + 1);
}

TEST(HelixSimGrid, ComponentsAreFourConnected) {
    const int nx = 6;
    const int ny = 4;
    // . X . . X X
    // X X . . . X
    // . . . X . .
    // . . X . . .
    const char* rows[4] = {".X..XX", "XX...X", "...X..", "..X..."};
    Mask mask(nx * ny, 0);
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            mask[j * nx + i] = rows[j][i] == 'X' ? 1 : 0;
        }
    }
    std::vector<int32_t> labels;
    std::vector<int> sizes;
    const int n = labelComponents4(mask, nx, ny, labels, sizes);
    ASSERT_EQ(n, 4);  // the diagonal pair (3,2)-(2,3) is two components
    EXPECT_EQ(sizes, (std::vector<int>{3, 3, 1, 1}));
    EXPECT_EQ(labels[0 * nx + 1], 1);
    EXPECT_EQ(labels[1 * nx + 0], 1);
    EXPECT_EQ(labels[0 * nx + 4], 2);
    EXPECT_EQ(labels[1 * nx + 5], 2);
    EXPECT_EQ(labels[2 * nx + 3], 3);
    EXPECT_EQ(labels[3 * nx + 2], 4);
    EXPECT_EQ(labels[0], 0);
}

// =============================================================================
// Path planner
// =============================================================================

TEST(HelixSimPath, StraightLine) {
    const NavGrid grid = makeUnitGrid(10, 3);
    const PathResult path = planPath(grid, {0.5, 1.5}, {9.5, 1.5});
    ASSERT_TRUE(path.found);
    EXPECT_EQ(path.cells.size(), 10u);
    ASSERT_EQ(path.waypoints.size(), 2u);
    EXPECT_NEAR(path.length, 9.0, 1e-12);
    EXPECT_NEAR(path.raw_length, 9.0, 1e-12);
    EXPECT_NEAR((path.waypoints.front() - Eigen::Vector2d(0.5, 1.5)).norm(), 0.0, 1e-12);
    EXPECT_NEAR((path.waypoints.back() - Eigen::Vector2d(9.5, 1.5)).norm(), 0.0, 1e-12);

    // Off-centre end points are kept exactly.
    const PathResult off = planPath(grid, {0.2, 1.9}, {9.7, 1.1});
    ASSERT_TRUE(off.found);
    ASSERT_EQ(off.waypoints.size(), 2u);
    EXPECT_NEAR(off.length, std::hypot(9.5, 0.8), 1e-12);

    // A free diagonal.
    const NavGrid square = makeUnitGrid(6, 6);
    const PathResult diag = planPath(square, {0.5, 0.5}, {5.5, 5.5});
    ASSERT_TRUE(diag.found);
    EXPECT_EQ(diag.cells.size(), 6u);
    EXPECT_EQ(diag.waypoints.size(), 2u);
    EXPECT_NEAR(diag.length, 5.0 * std::sqrt(2.0), 1e-12);

    // Same cell.
    const PathResult same = planPath(square, {2.2, 2.2}, {2.8, 2.6});
    ASSERT_TRUE(same.found);
    EXPECT_EQ(same.cells.size(), 1u);
    EXPECT_EQ(same.waypoints.size(), 2u);
    EXPECT_NEAR(same.length, std::hypot(0.6, 0.4), 1e-12);
}

TEST(HelixSimPath, GoesAroundAWall) {
    NavGrid grid = makeUnitGrid(9, 9);
    for (int j = 0; j <= 6; ++j) {
        block(grid, 4, j);  // wall with a gap at j = 7, 8
    }
    const Eigen::Vector2d start(1.5, 1.5);
    const Eigen::Vector2d goal(7.5, 1.5);
    EXPECT_FALSE(lineOfSight(grid, start, goal));
    const PathResult raw = planPath(grid, start, goal, false);
    const PathResult path = planPath(grid, start, goal);
    ASSERT_TRUE(raw.found);
    ASSERT_TRUE(path.found);

    // Raw chain: 8-connected, navigable, never cutting a corner.
    ASSERT_EQ(raw.cells, path.cells);
    for (std::size_t k = 0; k < raw.cells.size(); ++k) {
        const int i = raw.cells[k] % grid.nx;
        const int j = raw.cells[k] / grid.nx;
        ASSERT_TRUE(grid.isNavigable(i, j));
        if (k == 0) continue;
        const int pi = raw.cells[k - 1] % grid.nx;
        const int pj = raw.cells[k - 1] / grid.nx;
        ASSERT_LE(std::abs(i - pi), 1);
        ASSERT_LE(std::abs(j - pj), 1);
        ASSERT_TRUE(i != pi || j != pj);
        if (i != pi && j != pj) {
            ASSERT_TRUE(grid.isNavigable(i, pj));
            ASSERT_TRUE(grid.isNavigable(pi, j));
        }
    }
    // The optimal 8-connected chain: 5 diagonals up, 1 straight through the
    // gap ... its cost is known: up to row 7 needs 6 rows, across needs 6 columns.
    EXPECT_NEAR(raw.raw_length, raw.length, 1e-12);
    EXPECT_EQ(raw.waypoints.size(), raw.cells.size());

    // Smoothed: shorter than the chain, longer than the straight line, at least
    // the taut path around the wall end (through the gap cell row 7).
    EXPECT_LT(path.waypoints.size(), raw.waypoints.size());
    EXPECT_LE(path.length, raw.length + 1e-12);
    EXPECT_GT(path.length, (goal - start).norm());
    const double taut = 2.0 * std::hypot(2.5, 5.5) + 1.0;  // via the corners (4,7) and (5,7)
    EXPECT_GE(path.length, taut - 1e-9);
    EXPECT_LE(path.length, taut + 2.0);
    for (std::size_t k = 1; k < path.waypoints.size(); ++k) {
        EXPECT_TRUE(lineOfSight(grid, path.waypoints[k - 1], path.waypoints[k])) << "segment " << k;
    }
    EXPECT_NEAR((path.waypoints.front() - start).norm(), 0.0, 1e-12);
    EXPECT_NEAR((path.waypoints.back() - goal).norm(), 0.0, 1e-12);
    EXPECT_NEAR(path.length, pathLength(path.waypoints), 1e-12);

    // Deterministic.
    const PathResult again = planPath(grid, start, goal);
    ASSERT_EQ(again.waypoints.size(), path.waypoints.size());
    for (std::size_t k = 0; k < path.waypoints.size(); ++k) {
        EXPECT_EQ(again.waypoints[k].x(), path.waypoints[k].x());
        EXPECT_EQ(again.waypoints[k].y(), path.waypoints[k].y());
    }
    EXPECT_EQ(again.expanded, path.expanded);
}

TEST(HelixSimPath, UnreachableGoal) {
    NavGrid grid = makeUnitGrid(9, 9);
    for (int j = 0; j < 9; ++j) {
        block(grid, 4, j);  // full wall
    }
    const PathResult path = planPath(grid, {1.5, 1.5}, {7.5, 1.5});
    EXPECT_FALSE(path.found);
    EXPECT_TRUE(path.waypoints.empty());
    EXPECT_EQ(path.length, 0.0);
    EXPECT_GT(path.expanded, 0);

    // A diagonal-only opening is not a passage (no corner cutting).
    NavGrid pinch = makeUnitGrid(4, 4);
    for (int k = 0; k < 4; ++k) {
        for (int m = 0; m < 4; ++m) {
            if (!((k < 2 && m < 2) || (k >= 2 && m >= 2))) {
                block(pinch, k, m);
            }
        }
    }
    EXPECT_FALSE(planPath(pinch, {0.5, 0.5}, {3.5, 3.5}).found);
    EXPECT_FALSE(lineOfSight(pinch, {0.5, 0.5}, {3.5, 3.5}));

    // End points that are not navigable or outside the grid.
    EXPECT_FALSE(planPath(grid, {4.5, 1.5}, {7.5, 1.5}).found);
    EXPECT_FALSE(planPath(grid, {1.5, 1.5}, {4.5, 1.5}).found);
    EXPECT_FALSE(planPath(grid, {-0.5, 1.5}, {1.5, 1.5}).found);
    EXPECT_FALSE(planPath(grid, {1.5, 1.5}, {1.5, 9.5}).found);
}

TEST(HelixSimPath, LineOfSight) {
    NavGrid grid = makeUnitGrid(8, 8);
    EXPECT_TRUE(lineOfSight(grid, {0.5, 0.5}, {7.5, 7.5}));
    EXPECT_TRUE(lineOfSight(grid, {0.5, 3.5}, {7.5, 3.5}));
    EXPECT_TRUE(lineOfSight(grid, {7.2, 6.9}, {0.1, 0.3}));
    EXPECT_TRUE(lineOfSight(grid, {3.3, 3.3}, {3.3, 3.3}));
    block(grid, 3, 4);
    // The main diagonal passes the corner (4,4) between cells (3,4) and (4,3).
    EXPECT_FALSE(lineOfSight(grid, {0.5, 0.5}, {7.5, 7.5}));
    EXPECT_FALSE(lineOfSight(grid, {7.5, 7.5}, {0.5, 0.5}));
    EXPECT_FALSE(lineOfSight(grid, {0.5, 4.5}, {7.5, 4.5}));
    EXPECT_TRUE(lineOfSight(grid, {0.5, 5.5}, {7.5, 5.5}));
    EXPECT_TRUE(lineOfSight(grid, {0.5, 0.5}, {7.5, 2.5}));
    // A line clipping only the blocked cell's corner region.
    EXPECT_FALSE(lineOfSight(grid, {2.5, 4.5}, {3.9, 5.5}));
    EXPECT_TRUE(lineOfSight(grid, {2.5, 5.1}, {3.9, 5.5}));
    // End points outside the grid or on a blocked cell.
    EXPECT_FALSE(lineOfSight(grid, {0.5, 0.5}, {8.5, 0.5}));
    EXPECT_FALSE(lineOfSight(grid, {3.5, 4.5}, {0.5, 0.5}));

    // Brute-force cross-check by dense sampling on a random grid.
    std::mt19937 rng(11);
    NavGrid noisy = makeUnitGrid(12, 12);
    for (auto& m : noisy.navigable) {
        m = (rng() % 6 == 0) ? 0 : 1;
    }
    std::uniform_real_distribution<double> uni(0.0, 12.0);
    int visible = 0;
    for (int trial = 0; trial < 2000; ++trial) {
        const Eigen::Vector2d a(uni(rng), uni(rng));
        const Eigen::Vector2d b(uni(rng), uni(rng));
        bool sampled_free = true;
        for (int s = 0; s <= 4000 && sampled_free; ++s) {
            sampled_free = noisy.isNavigableAt(a + (b - a) * (s / 4000.0));
        }
        const bool los = lineOfSight(noisy, a, b);
        if (los) {
            ASSERT_TRUE(sampled_free) << "trial " << trial;  // never sees through a cell
            ++visible;
        }
        if (!sampled_free) {
            ASSERT_FALSE(los) << "trial " << trial;
        }
    }
    EXPECT_GT(visible, 50);
}

TEST(HelixSimPath, SnapToNavigable) {
    NavGrid grid = makeUnitGrid(8, 5);
    for (int i = 2; i <= 5; ++i) {
        for (int j = 1; j <= 3; ++j) {
            block(grid, i, j);  // 4 x 3 obstacle
        }
    }
    Eigen::Vector2d out(-1.0, -1.0);
    // A navigable point snaps to itself.
    ASSERT_TRUE(snapToNavigable(grid, {0.3, 0.7}, 0.0, out));
    EXPECT_EQ(out.x(), 0.3);
    EXPECT_EQ(out.y(), 0.7);
    // Inside the obstacle, nearest free cell centre is (1.5, 2.5) at 0.9 m.
    ASSERT_TRUE(snapToNavigable(grid, {2.4, 2.5}, 1.0, out));
    EXPECT_NEAR(out.x(), 1.5, 1e-12);
    EXPECT_NEAR(out.y(), 2.5, 1e-12);
    EXPECT_FALSE(snapToNavigable(grid, {2.4, 2.5}, 0.85, out));
    // Deep inside: (3.9, 2.5) is 1.9 from row 0 / row 4 centres ... nearest is
    // (3.5, 0.5) or (3.5, 4.5) at hypot(0.4, 2.0); the lower cell index wins.
    ASSERT_TRUE(snapToNavigable(grid, {3.9, 2.5}, 3.0, out));
    EXPECT_NEAR(out.x(), 3.5, 1e-12);
    EXPECT_NEAR(out.y(), 0.5, 1e-12);
    EXPECT_FALSE(snapToNavigable(grid, {3.9, 2.5}, 2.0, out));
    // Outside the grid.
    ASSERT_TRUE(snapToNavigable(grid, {-0.4, 2.5}, 1.0, out));
    EXPECT_NEAR(out.x(), 0.5, 1e-12);
    EXPECT_NEAR(out.y(), 2.5, 1e-12);
    EXPECT_FALSE(snapToNavigable(grid, {-5.0, 2.5}, 1.0, out));
    // The snapped point is always navigable.
    EXPECT_TRUE(grid.isNavigableAt(out));
}

TEST(HelixSimPath, NavGridFileRoundTrip) {
    TempDir tmp;
    NavGrid grid = makeUnitGrid(7, 5);
    grid.resolution = 0.05;
    grid.ix0 = -12;
    grid.iy0 = 3;
    block(grid, 2, 2);
    grid.footprint[4] = 1;
    grid.occupied[9] = 1;
    grid.distance[11] = 0.42f;
    ASSERT_TRUE(writeNavGrid(tmp.path + "/nav.bin", grid));
    NavGrid back;
    std::string error;
    ASSERT_TRUE(readNavGrid(tmp.path + "/nav.bin", back, &error)) << error;
    EXPECT_EQ(back.nx, 7);
    EXPECT_EQ(back.ny, 5);
    EXPECT_EQ(back.ix0, -12);
    EXPECT_EQ(back.iy0, 3);
    EXPECT_EQ(back.resolution, 0.05);
    EXPECT_EQ(back.navigable, grid.navigable);
    EXPECT_EQ(back.footprint, grid.footprint);
    EXPECT_EQ(back.occupied, grid.occupied);
    EXPECT_EQ(back.distance, grid.distance);
    // Lattice convention.
    int i = -1;
    int j = -1;
    ASSERT_TRUE(back.cellOf(-0.599, 0.151, i, j));
    EXPECT_EQ(i, 0);
    EXPECT_EQ(j, 0);
    EXPECT_NEAR(back.centre(0, 0).x(), -0.575, 1e-12);
    EXPECT_NEAR(back.centre(0, 0).y(), 0.175, 1e-12);
    EXPECT_FALSE(back.cellOf(-0.61, 0.151, i, j));
    writeText(tmp.path + "/bad.bin", "not a nav grid at all");
    EXPECT_FALSE(readNavGrid(tmp.path + "/bad.bin", back, &error));
    ASSERT_TRUE(writeNavPgm(tmp.path + "/nav.pgm", grid));
}

// =============================================================================
// Prepare: surface samples and ground-truth voxels
// =============================================================================

TEST(HelixSimPrepare, SurfaceSamplesAreAreaWeightedAndSeeded) {
    const Scene floor = makeFloor(1.0f);  // 4 m^2
    std::vector<SurfaceSample> a, b, c;
    sampleSurface(floor, 0.01, 5, a);
    sampleSurface(floor, 0.01, 5, b);
    sampleSurface(floor, 0.01, 6, c);
    ASSERT_EQ(a.size(), 40000u);
    ASSERT_EQ(b.size(), a.size());
    ASSERT_EQ(c.size(), a.size());
    bool differs = false;
    double sx = 0.0;
    double sy = 0.0;
    int quadrant = 0;
    for (std::size_t k = 0; k < a.size(); ++k) {
        ASSERT_EQ(a[k].position, b[k].position);
        differs = differs || a[k].position != c[k].position;
        ASSERT_EQ(a[k].label, 1);
        ASSERT_EQ(a[k].position.z(), 0.0f);
        ASSERT_LE(std::abs(a[k].position.x()), 1.0f);
        ASSERT_LE(std::abs(a[k].position.y()), 1.0f);
        sx += a[k].position.x();
        sy += a[k].position.y();
        quadrant += (a[k].position.x() > 0.0f && a[k].position.y() > 0.0f) ? 1 : 0;
    }
    EXPECT_TRUE(differs);
    // Uniform over the square: mean near 0, a quarter of the samples per quadrant.
    EXPECT_NEAR(sx / a.size(), 0.0, 0.02);
    EXPECT_NEAR(sy / a.size(), 0.0, 0.02);
    EXPECT_NEAR(quadrant / double(a.size()), 0.25, 0.01);
    // Every 5 cm voxel of the floor is hit.
    VoxelSet set;
    buildGtVoxels(a, 0.05, 0.9, set);
    EXPECT_EQ(set.size(), 40u * 40u);
    EXPECT_EQ(set.numConsistent(), set.size());
    EXPECT_EQ(set.numIgnore(), 0u);
    // A tiny triangle still gets one sample.
    Scene tiny = makeFloor(0.001f);
    std::vector<SurfaceSample> t;
    sampleSurface(tiny, 0.01, 1, t);
    EXPECT_EQ(t.size(), 2u);
}

TEST(HelixSimPrepare, VoxelMajorityAndConsistency) {
    std::vector<SurfaceSample> samples;
    auto add = [&](float x, float y, float z, int label, int count) {
        for (int k = 0; k < count; ++k) {
            samples.push_back({Eigen::Vector3f(x, y, z), static_cast<uint8_t>(label)});
        }
    };
    add(0.01f, 0.01f, 0.01f, 4, 9);    // voxel (0,0,0): 90 % chair
    add(0.04f, 0.04f, 0.04f, 6, 1);
    add(0.06f, 0.01f, 0.01f, 4, 8);    // voxel (1,0,0): 80 %
    add(0.06f, 0.01f, 0.01f, 6, 2);
    add(-0.01f, 0.01f, 0.01f, 255, 3); // voxel (-1,0,0): ignore only
    add(0.01f, -0.06f, 0.26f, 9, 2);   // voxel (0,-2,5): tie -> lowest id
    add(0.01f, -0.06f, 0.26f, 3, 2);
    add(0.01f, 0.11f, 0.0f, 255, 5);   // voxel (0,2,0): ignore majority, mixed
    add(0.01f, 0.11f, 0.0f, 2, 4);
    add(0.21f, 0.21f, 0.21f, 255, 2);  // voxel (4,4,4): real class wins the tie with ignore
    add(0.21f, 0.21f, 0.21f, 36, 2);
    VoxelSet set;
    buildGtVoxels(samples, 0.05, 0.9, set);
    ASSERT_EQ(set.size(), 6u);
    for (std::size_t k = 1; k < set.size(); ++k) {
        const GtVoxel& p = set.voxels[k - 1];
        const GtVoxel& q = set.voxels[k];
        ASSERT_TRUE(p.ix < q.ix || (p.ix == q.ix && (p.iy < q.iy || (p.iy == q.iy && p.iz < q.iz))));
    }
    auto at = [&](int ix, int iy, int iz) -> const GtVoxel& {
        const int k = set.find(ix, iy, iz);
        EXPECT_GE(k, 0);
        return set.voxels[std::max(k, 0)];
    };
    EXPECT_EQ(at(0, 0, 0).label, 4);
    EXPECT_TRUE(at(0, 0, 0).consistent());
    EXPECT_EQ(at(0, 0, 0).num_samples, 10);
    EXPECT_EQ(at(1, 0, 0).label, 4);
    EXPECT_FALSE(at(1, 0, 0).consistent());
    EXPECT_EQ(at(-1, 0, 0).label, kIgnoreLabel);
    EXPECT_TRUE(at(-1, 0, 0).consistent());
    EXPECT_EQ(at(0, -2, 5).label, 3);
    EXPECT_FALSE(at(0, -2, 5).consistent());
    EXPECT_EQ(at(0, 2, 0).label, kIgnoreLabel);
    EXPECT_FALSE(at(0, 2, 0).consistent());
    EXPECT_EQ(at(4, 4, 4).label, 36);
    EXPECT_EQ(set.find(7, 7, 7), -1);
    EXPECT_EQ(set.findPoint(Eigen::Vector3d(0.07, 0.02, 0.03)), set.find(1, 0, 0));
    EXPECT_EQ(set.findPoint(Eigen::Vector3f(-0.001f, 0.02f, 0.03f)), set.find(-1, 0, 0));
    EXPECT_EQ(set.numIgnore(), 2u);
    EXPECT_EQ(set.numConsistent(), 2u);
    EXPECT_NEAR(set.centre(at(-1, 0, 0)).x(), -0.025, 1e-12);

    // File round trip, flags included.
    set.voxels[2].flags |= kVoxelObservable | kVoxelObservableFront;
    TempDir tmp;
    ASSERT_TRUE(writeVoxels(tmp.path + "/voxels.bin", set));
    VoxelSet back;
    std::string error;
    ASSERT_TRUE(readVoxels(tmp.path + "/voxels.bin", back, &error)) << error;
    ASSERT_EQ(back.size(), set.size());
    EXPECT_EQ(back.resolution, 0.05);
    for (std::size_t k = 0; k < set.size(); ++k) {
        EXPECT_EQ(back.voxels[k].ix, set.voxels[k].ix);
        EXPECT_EQ(back.voxels[k].iy, set.voxels[k].iy);
        EXPECT_EQ(back.voxels[k].iz, set.voxels[k].iz);
        EXPECT_EQ(back.voxels[k].label, set.voxels[k].label);
        EXPECT_EQ(back.voxels[k].flags, set.voxels[k].flags);
        EXPECT_EQ(back.voxels[k].num_samples, set.voxels[k].num_samples);
    }
    EXPECT_EQ(back.numObservable(), 1u);
    EXPECT_EQ(back.find(4, 4, 4), set.find(4, 4, 4));
    writeText(tmp.path + "/bad.bin", "HSIMVGT1");
    EXPECT_FALSE(readVoxels(tmp.path + "/bad.bin", back, &error));
}

// =============================================================================
// Prepare: navigable mask, observable set, start poses
// =============================================================================

TEST(HelixSimPrepare, NavigableMaskOfABoxRoom) {
    const Scene room = makeProtocolRoom();  // 6 x 5 x 2.5 m
    PrepareConfig config;
    std::vector<SurfaceSample> samples;
    sampleSurface(room, config.sample_spacing, 3, samples);
    NavGrid grid;
    NavReport report;
    buildNavGrid(samples, room.bbox_min, room.bbox_max, {Eigen::Vector2d(0.0, 0.0)}, config, grid, report);
    EXPECT_EQ(report.mode, "seeded");
    EXPECT_EQ(report.num_free_components, 1);
    EXPECT_EQ(report.num_navigable_components, 1);
    EXPECT_EQ(report.num_real_poses_in_navigable, 1);
    // Lattice-aligned grid with the 0.5 m margin.
    EXPECT_EQ(grid.ix0, -70);
    EXPECT_EQ(grid.iy0, -60);
    EXPECT_NEAR(report.footprint_area, 30.0, 1.2);
    // Interior shrunk by the clearance on every side: 5.4 x 4.4 m, within one
    // cell ring.
    EXPECT_NEAR(report.navigable_area, 5.4 * 4.4, 2.0);
    EXPECT_NEAR(grid.navigableArea(), report.navigable_area, 1e-9);
    EXPECT_TRUE(grid.isNavigableAt(0.0, 0.0));
    EXPECT_TRUE(grid.isNavigableAt(2.5, 2.0));
    EXPECT_FALSE(grid.isNavigableAt(2.85, 0.0));   // 0.15 m from the +x wall
    EXPECT_FALSE(grid.isNavigableAt(0.0, -2.35));
    EXPECT_FALSE(grid.isNavigableAt(3.2, 0.0));    // outside the room
    for (int c = 0; c < grid.numCells(); ++c) {
        if (grid.navigable[c] != 0) {
            ASSERT_GE(grid.distance[c], config.clearance - 1e-6);
            ASSERT_NE(grid.footprint[c], 0);
            ASSERT_EQ(grid.occupied[c], 0);
        }
    }

    // No real pose inside: fall back to the largest component, same mask.
    NavGrid fallback;
    NavReport fallback_report;
    buildNavGrid(samples, room.bbox_min, room.bbox_max, {Eigen::Vector2d(10.0, 10.0)}, config,
                 fallback, fallback_report);
    EXPECT_EQ(fallback_report.mode, "fallback_largest");
    EXPECT_EQ(fallback_report.num_real_poses_in_grid, 0);
    EXPECT_EQ(fallback.navigable, grid.navigable);
    buildNavGrid(samples, room.bbox_min, room.bbox_max, {}, config, fallback, fallback_report);
    EXPECT_EQ(fallback_report.mode, "fallback_largest");
    EXPECT_EQ(fallback.navigable, grid.navigable);
}

TEST(HelixSimPrepare, TrajectorySeedsOneOfTwoRooms) {
    Scene room = makeProtocolRoom();
    addWallAtX(room, 1.0f, -2.5f, 2.5f, 0.0f, 2.5f);  // splits it: 4 m wide and 2 m wide
    PrepareConfig config;
    std::vector<SurfaceSample> samples;
    sampleSurface(room, config.sample_spacing, 3, samples);
    NavGrid grid;
    NavReport report;
    // Seed the SMALLER part: the trajectory decides, not the size.
    buildNavGrid(samples, room.bbox_min, room.bbox_max, {Eigen::Vector2d(2.0, 0.0)}, config, grid, report);
    EXPECT_EQ(report.mode, "seeded");
    EXPECT_EQ(report.num_free_components, 2);
    EXPECT_EQ(report.num_navigable_components, 1);
    EXPECT_TRUE(grid.isNavigableAt(2.0, 1.0));
    EXPECT_FALSE(grid.isNavigableAt(-1.0, 0.0));
    EXPECT_NEAR(report.navigable_area, 1.4 * 4.4, 1.0);
    EXPECT_NEAR(report.free_area, (1.4 + 3.4) * 4.4, 2.0);
    // Both seeded.
    buildNavGrid(samples, room.bbox_min, room.bbox_max,
                 {Eigen::Vector2d(2.0, 0.0), Eigen::Vector2d(-1.0, 0.0)}, config, grid, report);
    EXPECT_EQ(report.num_navigable_components, 2);
    EXPECT_NEAR(report.navigable_area, report.free_area, 1e-9);
    // None seeded: the larger part.
    buildNavGrid(samples, room.bbox_min, room.bbox_max, {}, config, grid, report);
    EXPECT_EQ(report.mode, "fallback_largest");
    EXPECT_TRUE(grid.isNavigableAt(-1.0, 0.0));
    EXPECT_FALSE(grid.isNavigableAt(2.0, 1.0));
    // No path between the two parts on the both-seeded grid.
    buildNavGrid(samples, room.bbox_min, room.bbox_max,
                 {Eigen::Vector2d(2.0, 0.0), Eigen::Vector2d(-1.0, 0.0)}, config, grid, report);
    EXPECT_FALSE(planPath(grid, {-1.0, 0.0}, {2.0, 0.0}).found);
    EXPECT_TRUE(planPath(grid, {-2.0, -1.5}, {0.0, 1.5}).found);
}

TEST(HelixSimPrepare, ObservableSetOfABoxRoom) {
    // Planes 2 cm off the voxel lattice, so a hit point and the samples of its
    // surface always share a voxel.
    const Scene room = makeRoom(Eigen::Vector3f(-2.98f, -2.48f, 0.02f), Eigen::Vector3f(3.02f, 2.52f, 2.52f));
    Bvh bvh;
    bvh.build(room.vertices, room.faces);
    PrepareConfig config;
    config.camera.width = 53;  // quarter resolution keeps the test fast
    config.camera.height = 30;
    std::vector<SurfaceSample> samples;
    sampleSurface(room, config.sample_spacing, 3, samples);
    VoxelSet set;
    buildGtVoxels(samples, config.resolution, config.consistency, set);
    NavGrid grid;
    NavReport nav;
    buildNavGrid(samples, room.bbox_min, room.bbox_max, {Eigen::Vector2d(0.0, 0.0)}, config, grid, nav);

    const std::vector<Eigen::Vector2d> viewpoints = observableViewpoints(grid, config);
    ASSERT_GT(viewpoints.size(), 300u);  // about 23.8 m^2 / 0.0625 m^2
    ASSERT_LT(viewpoints.size(), 460u);
    for (const auto& vp : viewpoints) {
        ASSERT_TRUE(grid.isNavigableAt(vp));
        // On the 0.25 m lattice (cell centres at 0.025 + k * 0.25).
        ASSERT_NEAR(std::remainder(vp.x() - 0.025, 0.25), 0.0, 1e-9);
        ASSERT_NEAR(std::remainder(vp.y() - 0.025, 0.25), 0.0, 1e-9);
    }

    ObservableReport report;
    computeObservable(room, bvh, grid, config, set, report);
    EXPECT_EQ(report.num_viewpoints, static_cast<int>(viewpoints.size()));
    EXPECT_EQ(report.num_frames, report.num_viewpoints * 8);
    EXPECT_EQ(report.num_backface_hits, 0);  // closed room seen from inside
    EXPECT_LT(report.num_hits_outside_vgt, report.num_in_range_hits / 1000);
    EXPECT_EQ(report.num_observable, set.numObservable());
    EXPECT_EQ(report.num_observable_front, report.num_observable);

    // The floor is seen; the ceiling (2.5 m) is above the upper frustum edge
    // within 4.5 m: 1.2 + 4.5 sin(9 deg) = 1.9 m.
    std::size_t floor = 0, floor_seen = 0, ceiling_seen = 0, high_seen = 0;
    for (const auto& v : set.voxels) {
        if (v.label == 1) {
            ++floor;
            floor_seen += v.observable() ? 1 : 0;
        }
        if (v.label == 21 && v.observable()) {
            ++ceiling_seen;
        }
        if (v.observable() && set.centre(v).z() > 1.2 + 4.5 * std::sin(9.0 * kDeg) + 0.05) {
            ++high_seen;
        }
    }
    ASSERT_GT(floor, 10000u);
    EXPECT_GT(floor_seen, floor * 95 / 100);
    EXPECT_EQ(ceiling_seen, 0u);
    EXPECT_EQ(high_seen, 0u);
    EXPECT_LT(set.numObservable(), set.size());

    // Running it again resets the flags first: same answer.
    const std::size_t first = set.numObservable();
    computeObservable(room, bvh, grid, config, set, report);
    EXPECT_EQ(set.numObservable(), first);
}

TEST(HelixSimPrepare, StartPosesFarthestPointSampling) {
    const Scene room = makeProtocolRoom();
    PrepareConfig config;
    std::vector<SurfaceSample> samples;
    sampleSurface(room, config.sample_spacing, 3, samples);
    std::vector<Eigen::Vector2d> walk;
    for (int k = 0; k <= 80; ++k) {
        walk.emplace_back(-2.0 + 0.05 * k, 0.3 * std::sin(0.2 * k));  // 4 m long
    }
    walk.emplace_back(2.95, 0.0);  // too close to the wall: not a candidate
    NavGrid grid;
    NavReport nav;
    buildNavGrid(samples, room.bbox_min, room.bbox_max, walk, config, grid, nav);

    auto minSeparation = [](const StartSet& set) {
        double best = 1e30;
        for (std::size_t a = 0; a < set.starts.size(); ++a) {
            for (std::size_t b = a + 1; b < set.starts.size(); ++b) {
                best = std::min(best, std::hypot(set.starts[a].x - set.starts[b].x,
                                                 set.starts[a].y - set.starts[b].y));
            }
        }
        return best;
    };

    // A 4 m walk offers at most 4 cells that are 1 m apart after a random
    // first pick, sometimes 5: the rest comes from the mask.
    StartSet set;
    selectStarts(grid, walk, config, "scene_test", nav.mode, set);
    ASSERT_EQ(set.starts.size(), 5u);
    EXPECT_EQ(set.scan, "scene_test");
    EXPECT_EQ(set.seed, config.seed);
    EXPECT_EQ(set.scan_seed, scanSeed(config.seed, "scene_test"));
    EXPECT_EQ(set.navigable_mode, "seeded");
    EXPECT_GT(set.num_trajectory_cells, 60);
    EXPECT_EQ(set.starts[0].how, "trajectory_seeded");
    int from_trajectory = 0;
    bool mask_phase = false;
    for (const auto& s : set.starts) {
        EXPECT_TRUE(grid.isNavigableAt(s.x, s.y));
        EXPECT_EQ(s.z, 1.2);
        EXPECT_GE(s.yaw, -kPi);
        EXPECT_LT(s.yaw, kPi);
        EXPECT_GE(s.clearance, 0.3 - 1e-6);
        if (s.how.rfind("trajectory", 0) == 0) {
            EXPECT_FALSE(mask_phase);  // trajectory picks come first
            ++from_trajectory;
            bool on_walk = false;
            for (const auto& p : walk) {
                on_walk = on_walk || (std::abs(p.x() - s.x) <= 0.025 + 1e-9 &&
                                      std::abs(p.y() - s.y) <= 0.025 + 1e-9);
            }
            EXPECT_TRUE(on_walk);
        } else {
            EXPECT_EQ(s.how, "navmask_fps");
            mask_phase = true;
        }
    }
    EXPECT_GE(from_trajectory, 3);
    EXPECT_GE(minSeparation(set), 1.0);
    EXPECT_NEAR(set.min_separation, minSeparation(set), 1e-9);

    // Deterministic, and the scan name changes the stream.
    StartSet again;
    selectStarts(grid, walk, config, "scene_test", nav.mode, again);
    EXPECT_EQ(startsToYaml(again), startsToYaml(set));
    StartSet other;
    selectStarts(grid, walk, config, "scene_other", nav.mode, other);
    EXPECT_NE(startsToYaml(other), startsToYaml(set));
    PrepareConfig reseeded = config;
    reseeded.seed = 99;
    selectStarts(grid, walk, reseeded, "scene_test", nav.mode, other);
    EXPECT_NE(other.starts[0].yaw, set.starts[0].yaw);

    // A camera that never moved: one trajectory start, four from the mask,
    // spread over the room.
    StartSet still;
    selectStarts(grid, {Eigen::Vector2d(0.01, 0.01), Eigen::Vector2d(0.02, 0.02)}, config, "scene_test",
                 nav.mode, still);
    ASSERT_EQ(still.starts.size(), 5u);
    EXPECT_EQ(still.num_trajectory_cells, 1);
    EXPECT_EQ(still.starts[0].how, "trajectory_seeded");
    EXPECT_NEAR(still.starts[0].x, 0.025, 1e-9);
    for (int k = 1; k < 5; ++k) {
        EXPECT_EQ(still.starts[k].how, "navmask_fps");
    }
    EXPECT_GT(minSeparation(still), 2.0);

    // No trajectory at all.
    StartSet none;
    selectStarts(grid, {}, config, "scene_test", "fallback_largest", none);
    ASSERT_EQ(none.starts.size(), 5u);
    EXPECT_EQ(none.starts[0].how, "navmask_seeded");
    EXPECT_EQ(none.navigable_mode, "fallback_largest");
    EXPECT_GT(minSeparation(none), 2.0);

    // An empty mask gives no start.
    NavGrid empty = grid;
    std::fill(empty.navigable.begin(), empty.navigable.end(), static_cast<uint8_t>(0));
    selectStarts(empty, walk, config, "scene_test", nav.mode, none);
    EXPECT_TRUE(none.starts.empty());

    // YAML round trip.
    TempDir tmp;
    ASSERT_TRUE(writeStartsYaml(tmp.path + "/starts.yaml", set));
    StartSet back;
    std::string error;
    ASSERT_TRUE(readStartsYaml(tmp.path + "/starts.yaml", back, &error)) << error;
    EXPECT_EQ(back.scan, set.scan);
    EXPECT_EQ(back.seed, set.seed);
    EXPECT_EQ(back.scan_seed, set.scan_seed);
    EXPECT_EQ(back.navigable_mode, set.navigable_mode);
    EXPECT_EQ(back.num_trajectory_cells, set.num_trajectory_cells);
    ASSERT_EQ(back.starts.size(), set.starts.size());
    for (std::size_t k = 0; k < set.starts.size(); ++k) {
        EXPECT_EQ(back.starts[k].id, static_cast<int>(k));
        EXPECT_NEAR(back.starts[k].x, set.starts[k].x, 1e-9);
        EXPECT_NEAR(back.starts[k].y, set.starts[k].y, 1e-9);
        EXPECT_EQ(back.starts[k].z, 1.2);
        EXPECT_NEAR(back.starts[k].yaw, set.starts[k].yaw, 1e-6);
        EXPECT_EQ(back.starts[k].how, set.starts[k].how);
        EXPECT_TRUE(grid.isNavigableAt(back.starts[k].x, back.starts[k].y));
    }
    EXPECT_EQ(startsToYaml(back), startsToYaml(set));  // the text is a fixed point
    EXPECT_FALSE(readStartsYaml(tmp.path + "/missing.yaml", back, &error));
    writeText(tmp.path + "/bad.yaml", "scan: x\nstarts: 3\n");
    EXPECT_FALSE(readStartsYaml(tmp.path + "/bad.yaml", back, &error));
}

TEST(HelixSimPrepare, ReadsRealPosesAndInstances) {
    TempDir tmp;
    writeText(tmp.path + "/poses.txt",
              "# helix_sim real poses v1\n"
              "# scan scene_test\n"
              "# stride 10 frames_total 40 frames_selected 4 poses_written 2 skipped_nonfinite 2\n"
              "# columns: frame_index then the 4x4 camera_to_world matrix\n"
              "0 1 0 0 0.5 0 1 0 -1.5 0 0 1 1.25 0 0 0 1\n"
              "\n"
              "20 0 -1 0 2 1 0 0 3 0 0 1 1.5 0 0 0 1\n"
              "30 0 -1 0 -inf 1 0 0 3 0 0 1 1.5 0 0 0 1\n");
    std::vector<RealPose> poses;
    int skipped = -1;
    std::string error;
    ASSERT_TRUE(readRealPoses(tmp.path + "/poses.txt", poses, &skipped, &error)) << error;
    ASSERT_EQ(poses.size(), 2u);
    EXPECT_EQ(skipped, 3);
    EXPECT_EQ(poses[0].frame_index, 0);
    EXPECT_EQ(poses[1].frame_index, 20);
    EXPECT_EQ(poses[0].camera_to_world(0, 3), 0.5);
    EXPECT_EQ(poses[0].camera_to_world(1, 3), -1.5);
    EXPECT_EQ(poses[0].camera_to_world(2, 3), 1.25);
    EXPECT_EQ(poses[1].camera_to_world(0, 1), -1.0);
    EXPECT_EQ(poses[1].camera_to_world(1, 0), 1.0);
    writeText(tmp.path + "/short.txt", "0 1 2 3\n");
    EXPECT_FALSE(readRealPoses(tmp.path + "/short.txt", poses, &skipped, &error));
    EXPECT_FALSE(readRealPoses(tmp.path + "/missing.txt", poses, &skipped, &error));

    Scene scene = makeFloor(1.0f);
    SceneInstance inst;
    inst.object_id = 7;
    inst.raw_label = "office chair";
    inst.nyu40 = 5;
    inst.sun37 = 4;
    inst.num_vertices = 4;
    inst.centroid = Eigen::Vector3f(0.5f, -0.25f, 0.4f);
    inst.bbox_min = Eigen::Vector3f(0.0f, -0.5f, 0.0f);
    inst.bbox_max = Eigen::Vector3f(1.0f, 0.0f, 0.8f);
    scene.instances.push_back(inst);
    ASSERT_TRUE(writeInstancesTsv(tmp.path + "/instances.tsv", scene));
    std::ifstream in(tmp.path + "/instances.tsv");
    std::string header, row;
    ASSERT_TRUE(static_cast<bool>(std::getline(in, header)));
    ASSERT_TRUE(static_cast<bool>(std::getline(in, row)));
    EXPECT_EQ(header.rfind("object_id\tsun37\tnyu40\tnum_vertices\tcx\tcy\tcz\tex\tey\tez", 0), 0u);
    EXPECT_EQ(row, "7\t4\t5\t4\t0.5000\t-0.2500\t0.4000\t1.0000\t0.5000\t0.8000\t0.0000\t-0.5000"
                   "\t0.0000\t1.0000\t0.0000\t0.8000\tchair\toffice chair");
}

TEST(HelixSimPrepare, ScanSeedDependsOnNameAndBase) {
    EXPECT_EQ(scanSeed(1, "scene0019_00"), scanSeed(1, "scene0019_00"));
    EXPECT_NE(scanSeed(1, "scene0019_00"), scanSeed(1, "scene0019_01"));
    EXPECT_NE(scanSeed(1, "scene0019_00"), scanSeed(2, "scene0019_00"));
}

// =============================================================================
// Stage S3: semantic model, mapper adapter, metrics, episode, replay
// =============================================================================

namespace {

#ifndef HELIX_SIM_SOURCE_DIR
#define HELIX_SIM_SOURCE_DIR "."
#endif

std::string sourcePath(const std::string& relative) {
    return std::string(HELIX_SIM_SOURCE_DIR) + "/" + relative;
}

/// Hand-made voxel set: a floor patch of nx * ny voxels at iz = 0, all
/// consistent and observable, label floor.
VoxelSet makeFloorSet(int ix0, int ix1, int iy0, int iy1) {
    VoxelSet set;
    set.resolution = 0.05;
    for (int ix = ix0; ix < ix1; ++ix) {
        for (int iy = iy0; iy < iy1; ++iy) {
            GtVoxel v;
            v.ix = ix;
            v.iy = iy;
            v.iz = 0;
            v.label = 1;
            v.flags = kVoxelConsistent | kVoxelObservable;
            v.num_samples = 25;
            set.voxels.push_back(v);
        }
    }
    set.finalize();
    return set;
}

void addVoxels(VoxelSet& set, int count, int iz, uint8_t label, uint8_t flags) {
    for (int i = 0; i < count; ++i) {
        GtVoxel v;
        v.ix = i;
        v.iy = 0;
        v.iz = iz;
        v.label = label;
        v.flags = flags;
        v.num_samples = 25;
        set.voxels.push_back(v);
    }
}

/// Drop the "volatile" object of a step line.
std::string withoutVolatile(const std::string& line) {
    const std::size_t at = line.find(", \"volatile\"");
    return at == std::string::npos ? line : line.substr(0, at) + "}";
}

MapperSettings protocolMapperSettings() {
    MapperSettings settings;
    std::string error;
    const SimConfig defaults = defaultSimConfig();
    const bool ok = loadMapperSettings(sourcePath("config/benchmark_scannet.yaml"),
                                       defaults.mapper_overrides, kNumSun37, settings, &error);
    EXPECT_TRUE(ok) << error;
    return settings;
}

}  // namespace

TEST(HelixSimSemantic, OracleAlphaAndIgnore) {
    OracleModel model(0.1);
    EXPECT_TRUE(model.isOracle());
    EXPECT_EQ(model.name(), "oracle");
    EXPECT_FLOAT_EQ(model.peakAlpha(), 334.0f);  // 1 + 37 / 0.1 - 37

    RenderedFrame frame;
    frame.width = 3;
    frame.height = 1;
    frame.label = {4, kIgnoreLabel, 36};
    std::vector<float> alpha(kNumSun37, -1.0f);
    ASSERT_TRUE(model.alpha(frame, 0, alpha.data()));
    double sum = 0.0;
    for (int c = 0; c < kNumSun37; ++c) {
        EXPECT_FLOAT_EQ(alpha[c], c == 4 ? 334.0f : 1.0f);
        sum += alpha[c];
    }
    EXPECT_DOUBLE_EQ(sum, 370.0);              // S = C / kappa
    EXPECT_DOUBLE_EQ(kNumSun37 / sum, 0.1);    // vacuity
    EXPECT_FALSE(model.alpha(frame, 1, alpha.data()));  // ignore: no semantic point
    ASSERT_TRUE(model.alpha(frame, 2, alpha.data()));
    EXPECT_FLOAT_EQ(alpha[36], 334.0f);

    SemanticModelConfig config;
    std::string error;
    EXPECT_NE(makeSemanticModel(config, &error), nullptr);
    config.model = "no_such_model";
    EXPECT_EQ(makeSemanticModel(config, &error), nullptr);
    EXPECT_NE(error.find("no_such_model"), std::string::npos);
    config.model = "oracle";
    config.oracle_vacuity = 0.0;
    EXPECT_EQ(makeSemanticModel(config, &error), nullptr);
}

TEST(HelixSimSemantic, IgnorePixelsGiveNoPointButCountForCoverage) {
    // Room with the +x wall (quad 3) relabelled ignore.
    Scene room = makeRoom(Eigen::Vector3f(-1.98f, -1.98f, 0.02f), Eigen::Vector3f(2.02f, 2.02f, 2.52f));
    for (int k = 12; k < 16; ++k) {
        room.vertex_sun37[k] = kIgnoreLabel;
    }
    Bvh bvh;
    bvh.build(room.vertices, room.faces);
    CameraModel camera;
    camera.mount_pitch_deg = 0.0;
    const Renderer renderer(room, bvh, camera);
    RenderOptions options;
    options.noise.enabled = false;
    RenderedFrame frame;
    renderer.render(makeBodyPose(0.0, 0.0, 1.2, 0.0), options, frame);  // looks at the +x wall

    int ignore_returns = 0;
    for (int32_t pixel : frame.returns) {
        ignore_returns += frame.label[pixel] == kIgnoreLabel ? 1 : 0;
    }
    ASSERT_GT(ignore_returns, 5000);

    OracleModel model(0.1);
    MapperFrame out;
    FrameBuildStats stats;
    buildMapperFrame(frame, model, &room, 7, 1.5, out, &stats);
    EXPECT_EQ(stats.returns, static_cast<int>(frame.returns.size()));
    EXPECT_EQ(stats.no_semantic, ignore_returns);
    EXPECT_EQ(stats.semantic_points, stats.returns - ignore_returns);
    ASSERT_EQ(out.numPoints(), static_cast<uint32_t>(stats.semantic_points));
    EXPECT_EQ(out.index, 7u);
    EXPECT_DOUBLE_EQ(out.timestamp, 1.5);
    EXPECT_FLOAT_EQ(out.origin[2], 1.2f);
    ASSERT_EQ(out.alpha.size(), out.gt.size() * kNumSun37);
    for (std::size_t i = 0; i < out.gt.size(); ++i) {
        ASSERT_LT(out.gt[i], kNumSun37);
        ASSERT_FLOAT_EQ(out.alpha[i * kNumSun37 + out.gt[i]], 334.0f);
        ASSERT_EQ(out.rgb[i * 3], 200);
        // The point is the measured point of its source pixel.
        ASSERT_EQ(out.xyz[i * 3], frame.point_noisy[out.pixel[i]].x());
    }
    // Ascending pixel order.
    EXPECT_TRUE(std::is_sorted(out.pixel.begin(), out.pixel.end()));

    // Coverage counts the ignore wall: its voxels are part of V_obs.
    std::vector<SurfaceSample> samples;
    sampleSurface(room, 0.01, 5, samples);
    VoxelSet set;
    buildGtVoxels(samples, 0.05, 0.9, set);
    for (auto& v : set.voxels) {
        v.flags |= kVoxelObservable;
    }
    CoverageTracker tracker(set);
    tracker.addFrame(frame);
    std::size_t ignore_hit = 0;
    for (std::size_t i = 0; i < set.size(); ++i) {
        ignore_hit += (tracker.hitMask()[i] != 0 && set.voxels[i].label == kIgnoreLabel) ? 1 : 0;
    }
    EXPECT_GT(ignore_hit, 500u);
}

namespace {
/// A pool with C = 37, R = 3, T = 4: class 6 has 3 looks at [1, 2) m only, class 1 one look per bin.
std::string writeTestPool(const std::string& dir) {
    const std::string path = dir + "/test.pool";
    std::ofstream out(path, std::ios::binary);
    out.write("HXNP", 4);
    const uint32_t head[4] = {1, 37, 3, 4};
    out.write(reinterpret_cast<const char*>(head), sizeof(head));
    for (int c = 0; c < 37; ++c) {
        for (int r = 0; r < 3; ++r) {
            uint32_t n = 0;
            if (c == 6 && r == 1) n = 3;
            if (c == 1) n = 1;
            out.write(reinterpret_cast<const char*>(&n), 4);
            std::vector<uint8_t> cls;
            std::vector<float> alpha;
            std::vector<float> resid;
            for (uint32_t k = 0; k < n; ++k) {
                // look k: top class 6 + k (6 = right, 7 and 8 = wrong), then 0, 1, 2
                cls.insert(cls.end(), {static_cast<uint8_t>(c == 1 ? 1 : 6 + k), 20, 21, 22});
                alpha.insert(alpha.end(), {50.0f + k, 3.0f, 2.0f, 1.5f});
                resid.push_back(66.0f);  // 2 on each of the other 33 classes
            }
            out.write(reinterpret_cast<const char*>(cls.data()), static_cast<std::streamsize>(cls.size()));
            out.write(reinterpret_cast<const char*>(alpha.data()), static_cast<std::streamsize>(alpha.size() * 4));
            out.write(reinterpret_cast<const char*>(resid.data()), static_cast<std::streamsize>(resid.size() * 4));
        }
    }
    return path;
}

RenderedFrame onePixel(uint8_t label, int instance, const Eigen::Vector3f& point, const Eigen::Vector3f& dir,
                       float range) {
    RenderedFrame f;
    f.width = 1;
    f.height = 1;
    f.label = {label};
    f.instance = {instance};
    f.point_true = {point};
    f.direction = {dir.normalized()};
    f.range_true = {range};
    return f;
}
}  // namespace

TEST(HelixSimPool, LooksAreDrawnPerGroupFromTheClassAndRangeBin) {
    TempDir tmp;
    const std::string path = writeTestPool(tmp.path);
    auto pool = std::make_shared<NoisePool>();
    std::string error;
    ASSERT_TRUE(pool->load(path, &error)) << error;
    EXPECT_EQ(pool->numClasses(), 37);
    EXPECT_EQ(pool->count(6, 1), 3u);
    EXPECT_EQ(pool->count(6, 0), 0u);
    EXPECT_EQ(NoisePool::rangeBin(0.5), 0);
    EXPECT_EQ(NoisePool::rangeBin(1.5), 1);
    EXPECT_EQ(NoisePool::rangeBin(3.0), 2);
    std::vector<float> a(37);
    pool->fillAlpha(6, 1, 2, a.data());
    EXPECT_FLOAT_EQ(a[8], 52.0f);   // look 2: top class 8
    EXPECT_FLOAT_EQ(a[20], 3.0f);
    EXPECT_FLOAT_EQ(a[5], 2.0f);    // resid / 33

    PoolModel model(pool, 1);
    const Eigen::Vector3f dir(1.0f, 0.2f, -0.3f);
    // The same group (instance, 1 m cell, sector, range bin) always gets the same look.
    std::vector<float> b(37), c(37);
    ASSERT_TRUE(model.alpha(onePixel(6, 5, {2.2f, 3.4f, 0.7f}, dir, 1.5f), 0, b.data()));
    ASSERT_TRUE(model.alpha(onePixel(6, 5, {2.7f, 3.9f, 0.2f}, dir, 1.6f), 0, c.data()));
    EXPECT_EQ(b, c);
    // A look at class 6 from [2, inf) m takes the nearest bin with looks, [1, 2).
    ASSERT_TRUE(model.alpha(onePixel(6, 5, {2.2f, 3.4f, 0.7f}, dir, 3.0f), 0, c.data()));
    const float peak = *std::max_element(c.begin(), c.end());
    EXPECT_GE(peak, 50.0f);
    // Over many groups all three looks are drawn.
    std::set<int> tops;
    for (int inst = 0; inst < 60; ++inst) {
        ASSERT_TRUE(model.alpha(onePixel(6, inst, {0.5f, 0.5f, 0.5f}, dir, 1.5f), 0, c.data()));
        tops.insert(static_cast<int>(std::max_element(c.begin(), c.end()) - c.begin()));
    }
    EXPECT_EQ(tops, (std::set<int>{6, 7, 8}));
    // Ignore gives no point; a class without looks gives a vacuous alpha.
    EXPECT_FALSE(model.alpha(onePixel(255, 5, {0.5f, 0.5f, 0.5f}, dir, 1.5f), 0, c.data()));
    ASSERT_TRUE(model.alpha(onePixel(9, 5, {0.5f, 0.5f, 0.5f}, dir, 1.5f), 0, c.data()));
    EXPECT_EQ(*std::min_element(c.begin(), c.end()), 1.0f);
    EXPECT_EQ(*std::max_element(c.begin(), c.end()), 1.0f);
    const std::string json = model.describeJson();
    EXPECT_NE(json.find("\"M1p\""), std::string::npos);
    EXPECT_NE(json.find("\"misses\": 1"), std::string::npos);
    // Another episode seed draws other looks for some groups.
    PoolModel other(pool, 2);
    int differ = 0;
    for (int inst = 0; inst < 30; ++inst) {
        ASSERT_TRUE(model.alpha(onePixel(6, inst, {0.5f, 0.5f, 0.5f}, dir, 1.5f), 0, b.data()));
        ASSERT_TRUE(other.alpha(onePixel(6, inst, {0.5f, 0.5f, 0.5f}, dir, 1.5f), 0, c.data()));
        differ += b != c ? 1 : 0;
    }
    EXPECT_GT(differ, 0);
    // A truncated file is refused.
    std::ofstream(tmp.path + "/bad.pool", std::ios::binary).write("HXNP", 4);
    EXPECT_FALSE(NoisePool().load(tmp.path + "/bad.pool", &error));
}

TEST(HelixSimSemantic, HbfRoundTrip) {
    MapperFrame frame;
    frame.index = 12;
    frame.timestamp = 3.25;
    frame.num_classes = kNumSun37;
    frame.origin = {{0.5f, -1.5f, 1.2f}};
    for (int i = 0; i < 5; ++i) {
        frame.xyz.insert(frame.xyz.end(), {0.1f * i, -0.2f * i, 0.3f * i});
        for (int c = 0; c < kNumSun37; ++c) {
            frame.alpha.push_back(c == i ? 334.0f : 1.0f);
        }
        frame.gt.push_back(static_cast<uint8_t>(i));
        frame.rgb.insert(frame.rgb.end(), {static_cast<uint8_t>(i), 20, 30});
    }
    TempDir tmp;
    const std::string path = tmp.path + "/000012.hbf";
    std::string error;
    ASSERT_TRUE(writeHbf(path, frame, &error)) << error;
    // Header 36 bytes, body N * (12 + 4 C + 1 + 3) (frame_format.py).
    EXPECT_EQ(std::filesystem::file_size(path), 36u + 5u * (12u + 4u * kNumSun37 + 4u));
    {
        std::ifstream in(path, std::ios::binary);
        char magic[4];
        uint32_t header[3];
        double timestamp = 0.0;
        in.read(magic, 4);
        in.read(reinterpret_cast<char*>(header), sizeof(header));
        in.read(reinterpret_cast<char*>(&timestamp), sizeof(timestamp));
        EXPECT_EQ(std::string(magic, 4), "HBF1");
        EXPECT_EQ(header[0], 5u);                             // N
        EXPECT_EQ(header[1], static_cast<uint32_t>(kNumSun37));  // C
        EXPECT_EQ(header[2], 12u);                            // frame index
        EXPECT_DOUBLE_EQ(timestamp, 3.25);
    }
    MapperFrame back;
    ASSERT_TRUE(readHbf(path, back, &error)) << error;
    EXPECT_EQ(back.index, frame.index);
    EXPECT_EQ(back.timestamp, frame.timestamp);
    EXPECT_EQ(back.origin, frame.origin);
    EXPECT_EQ(back.xyz, frame.xyz);
    EXPECT_EQ(back.alpha, frame.alpha);
    EXPECT_EQ(back.gt, frame.gt);
    EXPECT_EQ(back.rgb, frame.rgb);

    // A truncated file is refused.
    std::filesystem::resize_file(path, std::filesystem::file_size(path) - 1);
    EXPECT_FALSE(readHbf(path, back, &error));
    frame.rgb.pop_back();
    EXPECT_FALSE(writeHbf(tmp.path + "/bad.hbf", frame, &error));
}

TEST(HelixSimCoverage, AnalyticFloorFootprint) {
    // A camera looking straight down from 1 m sees a rectangle of the floor:
    // the hit voxels are the product of the voxel columns and rows that the
    // pixel centres fall in (closed form, no ray casting).
    const Scene room = makeRoom(Eigen::Vector3f(-1.98f, -1.98f, 0.02f), Eigen::Vector3f(2.02f, 2.02f, 3.02f));
    Bvh bvh;
    bvh.build(room.vertices, room.faces);
    CameraModel camera;
    camera.mount_pitch_deg = 90.0;
    const Renderer renderer(room, bvh, camera);
    const Eigen::Isometry3d pose = makeBodyPose(0.013, -0.007, 1.02, 0.3);
    RenderOptions options;  // noise on: coverage must use the noise-free hits
    options.key.seed = 5;
    RenderedFrame frame;
    renderer.render(pose, options, frame);
    ASSERT_EQ(frame.num_in_range, camera.numPixels());

    const VoxelSet set = makeFloorSet(-40, 41, -40, 41);  // floor z in [0, 0.05)
    std::set<std::pair<int, int>> expected;
    const Eigen::Vector3d origin = pose.translation();
    for (int j = 0; j < camera.height; ++j) {
        for (int i = 0; i < camera.width; ++i) {
            const Eigen::Vector3d ray = camera.pixelRayWorld(pose, i + 0.5, j + 0.5);
            const Eigen::Vector3d hit = origin + ray * ((0.02 - origin.z()) / ray.z());
            expected.insert({static_cast<int>(std::floor(hit.x() / 0.05)),
                             static_cast<int>(std::floor(hit.y() / 0.05))});
        }
    }
    // About (2 tan 43.5 deg) x (2 tan 29 deg) m^2 = 2.10 m^2 = 841 voxels.
    ASSERT_GT(expected.size(), 800u);
    ASSERT_LT(expected.size(), 1000u);

    CoverageTracker tracker(set);
    EXPECT_EQ(tracker.numObservable(), set.size());
    EXPECT_DOUBLE_EQ(tracker.coverage(), 0.0);
    const int fresh = tracker.addFrame(frame);
    EXPECT_EQ(static_cast<std::size_t>(fresh), expected.size());
    EXPECT_EQ(tracker.numHit(), expected.size());
    EXPECT_DOUBLE_EQ(tracker.coverage(), static_cast<double>(expected.size()) / set.size());
    for (std::size_t k = 0; k < set.size(); ++k) {
        const GtVoxel& v = set.voxels[k];
        ASSERT_EQ(tracker.hitMask()[k] != 0, expected.count({v.ix, v.iy}) > 0);
    }
    EXPECT_EQ(tracker.numInRangeHits(), camera.numPixels());
    EXPECT_EQ(tracker.numHitsOutsideGt(), 0);
    // The same frame again adds nothing.
    EXPECT_EQ(tracker.addFrame(frame), 0);
    EXPECT_EQ(tracker.numHit(), expected.size());
}

TEST(HelixSimCoverage, FirstFrameIsTheFrameThatHitAVoxelFirst) {
    // Two downward views of a floor, the second shifted by 0.5 m: a voxel keeps
    // the number of the first frame that hit it, and the counts match addFrame.
    const Scene room = makeRoom(Eigen::Vector3f(-1.98f, -1.98f, 0.02f), Eigen::Vector3f(2.02f, 2.02f, 3.02f));
    Bvh bvh;
    bvh.build(room.vertices, room.faces);
    CameraModel camera;
    camera.mount_pitch_deg = 90.0;
    const Renderer renderer(room, bvh, camera);
    RenderOptions options;
    RenderedFrame a, b;
    renderer.render(makeBodyPose(0.013, -0.007, 1.02, 0.3), options, a);
    renderer.render(makeBodyPose(0.513, -0.007, 1.02, 0.3), options, b);
    const VoxelSet set = makeFloorSet(-40, 41, -40, 41);
    CoverageTracker tracker(set);
    for (uint16_t f : tracker.firstFrame()) {
        ASSERT_EQ(f, 0);
    }
    const int fresh_a = tracker.addFrame(a);
    const int repeat = tracker.addFrame(a);
    const int fresh_b = tracker.addFrame(b);
    EXPECT_EQ(repeat, 0);
    ASSERT_GT(fresh_b, 0);
    int ones = 0, twos = 0, threes = 0;
    for (std::size_t k = 0; k < set.size(); ++k) {
        const uint16_t f = tracker.firstFrame()[k];
        ASSERT_EQ(f != 0, tracker.hitMask()[k] != 0);
        ones += f == 1;
        twos += f == 2;
        threes += f == 3;
    }
    EXPECT_EQ(ones, fresh_a);
    EXPECT_EQ(twos, 0);
    EXPECT_EQ(threes, fresh_b);
}

TEST(HelixSimCoverage, CloseLooksCountOnlyReturnsWithinTheirRange) {
    // A downward view of a floor from 1.02 m: ranges from 1.02 m (centre) to
    // about 1.5 m (corners). A 1.2 m close range marks the centre only; 10 m
    // marks exactly what the plain first-hit marks.
    const Scene room = makeRoom(Eigen::Vector3f(-1.98f, -1.98f, 0.02f), Eigen::Vector3f(2.02f, 2.02f, 3.02f));
    Bvh bvh;
    bvh.build(room.vertices, room.faces);
    CameraModel camera;
    camera.mount_pitch_deg = 90.0;
    const Renderer renderer(room, bvh, camera);
    RenderOptions options;
    RenderedFrame a;
    renderer.render(makeBodyPose(0.013, -0.007, 1.02, 0.3), options, a);
    const VoxelSet set = makeFloorSet(-40, 41, -40, 41);
    CoverageTracker tracker(set);
    tracker.setCloseRanges({1.2, 10.0});
    ASSERT_EQ(tracker.closeRanges().size(), 2u);
    tracker.addFrame(a);
    int near = 0, all = 0;
    for (std::size_t k = 0; k < set.size(); ++k) {
        const uint16_t f = tracker.firstFrame()[k];
        EXPECT_EQ(tracker.firstCloseFrame(1)[k], f);
        if (tracker.firstCloseFrame(0)[k] != 0) {
            ++near;
            EXPECT_EQ(tracker.firstCloseFrame(0)[k], 1);
            EXPECT_NE(f, 0);
            // the voxel centre lies within about 0.66 m (sqrt(1.2^2 - 1^2)) of the camera foot
            const Eigen::Vector3d c = set.centre(set.voxels[k]);
            EXPECT_LT(std::hypot(c.x() - 0.013, c.y() + 0.007), 0.75);
        }
        all += f != 0 ? 1 : 0;
    }
    EXPECT_GT(near, 0);
    EXPECT_LT(near, all);
}

TEST(HelixSimCoverage, OnlyObservableVoxelsCount) {
    VoxelSet set;
    set.resolution = 0.05;
    addVoxels(set, 10, 0, 1, kVoxelConsistent | kVoxelObservable);
    addVoxels(set, 10, 1, 1, kVoxelConsistent);  // in V_gt, not in V_obs
    set.finalize();
    CoverageTracker tracker(set);
    EXPECT_EQ(tracker.numObservable(), 10u);
    EXPECT_TRUE(tracker.addPoint(Eigen::Vector3f(0.02f, 0.02f, 0.02f)));
    EXPECT_FALSE(tracker.addPoint(Eigen::Vector3f(0.03f, 0.01f, 0.04f)));   // same voxel
    EXPECT_FALSE(tracker.addPoint(Eigen::Vector3f(0.02f, 0.02f, 0.07f)));   // not observable
    EXPECT_FALSE(tracker.addPoint(Eigen::Vector3f(5.0f, 5.0f, 5.0f)));      // not in V_gt
    EXPECT_TRUE(tracker.addPoint(Eigen::Vector3f(0.07f, 0.02f, 0.02f)));
    EXPECT_DOUBLE_EQ(tracker.coverage(), 0.2);
    EXPECT_EQ(tracker.numInRangeHits(), 5);
    EXPECT_EQ(tracker.numHitsNotObservable(), 1);
    EXPECT_EQ(tracker.numHitsOutsideGt(), 1);
}

TEST(HelixSimUsable, AMapInTwoPartsIsPlacedByTheLargerOne) {
    // Each part is accurate in itself. The best place for all of the map suits neither.
    using hesfm::HelixPlanarPose;
    const VoxelSet set = makeFloorSet(0, 200, 0, 40);  // 10 m x 2 m
    const HelixPlanarPose errors[2] = {HelixPlanarPose(0.4, -0.2, 0.3), HelixPlanarPose(-0.5, 0.1, -0.2)};
    for (const double share : {0.6, 0.35, 1.0}) {  // of the first part
        std::vector<SeenFrame> frames;
        std::vector<HelixPlanarPose> estimates;
        for (int k = 0; k < 30; ++k) {
            const bool first = k < 17;
            SeenFrame frame;
            frame.pose = HelixPlanarPose(0.3 * k, 1.0, 0.1 * k);
            for (std::size_t v = 0; v < set.size(); ++v) {
                if ((set.voxels[v].ix < share * 200.0 - 0.5) == first) {
                    frame.hits.push_back(static_cast<int32_t>(v));
                }
            }
            estimates.push_back(errors[first ? 0 : 1].compose(frame.pose));
            frames.push_back(frame);
        }
        UsableCoverage usable(set);
        EXPECT_LT(usable.shares(frames, frames.size(), estimates, {0.05}).front(), 0.05);
        const double placed = usable.placedShare(usable.placement(0.05), 0.05);
        const double larger = std::max(share, 1.0 - share);
        EXPECT_GE(placed, larger - 1e-9);
        EXPECT_LT(placed, larger + 0.02);  // a few voxels of the other part come to lie right
    }
}

TEST(HelixSimUsable, TheStandardScoresForgiveASlideAndTheUsableShareDoesNot) {
    using hesfm::HelixPlanarPose;
    const VoxelSet set = makeFloorSet(0, 200, 0, 40);  // 10 m x 2 m
    std::vector<SeenFrame> frames(2);
    frames[0].pose = HelixPlanarPose(1.0, 1.0, 0.3);
    frames[1].pose = HelixPlanarPose(8.0, 1.0, 2.0);
    for (std::size_t v = 0; v < set.size(); ++v) {
        if (set.voxels[v].ix < 160) {  // the last 2 m stay unseen
            frames[set.voxels[v].ix < 80 ? 0 : 1].hits.push_back(static_cast<int32_t>(v));
        }
    }
    const MapScores scores(set);
    std::vector<HelixPlanarPose> estimates = {frames[0].pose, frames[1].pose};
    const MapScores::Score exact = scores.scores(frames, 2, estimates, {0.05}).front();
    EXPECT_NEAR(exact.completion, 0.8, 0.006);  // the first unseen row lies within 5 cm
    EXPECT_DOUBLE_EQ(exact.precision, 1.0);
    // The floor of the second view slides 0.5 m to the right. Its points still lie on the floor.
    estimates[1].x += 0.5;
    const MapScores::Score slid = scores.scores(frames, 2, estimates, {0.05}).front();
    EXPECT_NEAR(slid.completion, 0.8, 0.012);  // a gap of 0.5 m in the middle, 0.5 m more at the end
    EXPECT_DOUBLE_EQ(slid.precision, 1.0);
    UsableCoverage usable(set);
    usable.shares(frames, 2, estimates, {0.05});
    EXPECT_NEAR(usable.placedShare(usable.placement(0.05), 0.05), 0.4, 1e-9);
    // It leaves the floor by 1 m at the side, half of its points are wrong.
    estimates[1].x -= 0.5;
    estimates[1].y += 1.0;
    const MapScores::Score apart = scores.scores(frames, 2, estimates, {0.05}).front();
    EXPECT_NEAR(apart.completion, 0.6, 0.015);  // the rows next to the edges lie within 5 cm
    EXPECT_NEAR(apart.precision, 0.75, 0.012);
}

TEST(HelixSimUsable, TheOptionsOfTheLocalization) {
    LocalizationConfig config;
    std::string error;
    EXPECT_EQ(config.first_draw, 0U);
    ASSERT_TRUE(parseLocalization("q_xy=3e-4;bias_scale=0.01;bias_psi=8.7e-4;draw=7;replays=8;first_draw=700", config, error)) << error;
    EXPECT_DOUBLE_EQ(config.drift.q_xy, 3e-4);
    EXPECT_DOUBLE_EQ(config.drift.bias_scale, 0.01);
    EXPECT_DOUBLE_EQ(config.drift.bias_psi, 8.7e-4);
    EXPECT_EQ(config.draw, 7U);
    EXPECT_EQ(config.replays, 8);
    EXPECT_EQ(config.first_draw, 700U);
    EXPECT_FALSE(parseLocalization("bias=1", config, error));
}

TEST(HelixSimUsable, TheTrajectoryErrorIsTheLeastOverAllFrames) {
    using hesfm::HelixPlanarPose;
    SimRng rng(11);
    std::vector<SeenFrame> frames(40);
    std::vector<HelixPlanarPose> exact, noisy;
    const HelixPlanarPose motion(3.0, -2.0, 2.5);
    for (SeenFrame& f : frames) {
        f.pose = HelixPlanarPose(rng.uniform(-5.0, 5.0), rng.uniform(-3.0, 3.0), rng.uniform(-3.0, 3.0));
        exact.push_back(motion.compose(f.pose));
        noisy.push_back(exact.back());
        noisy.back().x += rng.uniform(-0.3, 0.3);
        noisy.back().y += rng.uniform(-0.3, 0.3);
    }
    EXPECT_NEAR(fitTrajectory(frames, exact).error, 0.0, 1e-6);
    for (std::size_t i = 0; i < frames.size(); ++i) {
        const HelixPlanarPose p = fitTrajectory(frames, exact).motion.compose(exact[i]);
        EXPECT_NEAR(p.distanceTo(frames[i].pose), 0.0, 1e-9);
        EXPECT_NEAR(hesfm::helixWrapAngle(p.yaw - frames[i].pose.yaw), 0.0, 1e-9);
    }
    // The first estimates belong to the first frames.
    EXPECT_NEAR(fitTrajectory(frames, {exact[0], exact[1], exact[2]}).error, 0.0, 1e-6);
    // Against a search over the angle, the best shift takes the means off.
    double best = 1e9;
    for (double yaw = -2.6; yaw < -2.4; yaw += 1e-5) {
        const double c = std::cos(yaw), s = std::sin(yaw);
        double mx = 0.0, my = 0.0, sq = 0.0;
        for (std::size_t i = 0; i < frames.size(); ++i) {
            const double dx = c * noisy[i].x - s * noisy[i].y - frames[i].pose.x;
            const double dy = s * noisy[i].x + c * noisy[i].y - frames[i].pose.y;
            mx += dx / 40.0;
            my += dy / 40.0;
            sq += (dx * dx + dy * dy) / 40.0;
        }
        best = std::min(best, std::sqrt(sq - mx * mx - my * my));
    }
    const TrajectoryFit fit = fitTrajectory(frames, noisy);
    EXPECT_NEAR(fit.error, best, 1e-6);
    double sq = 0.0;
    for (std::size_t i = 0; i < frames.size(); ++i) {
        sq += std::pow(fit.motion.compose(noisy[i]).distanceTo(frames[i].pose), 2) / 40.0;
    }
    EXPECT_NEAR(std::sqrt(sq), best, 1e-6);
    EXPECT_GT(best, 0.1);
}

TEST(HelixSimCoverage, MapCoverageAndVacuityOfAHalfMappedFloor) {
    // 80 x 80 floor voxels; the map holds the half with x < 0 at vacuity 0.2.
    VoxelSet set = makeFloorSet(-40, 40, -40, 40);
    // Voxels outside V_obs never count.
    addVoxels(set, 50, 3, 0, kVoxelConsistent);
    set.finalize();
    int calls = 0;
    const MapQuery query = [&calls](const Eigen::Vector3d& centre, CellSample& sample) {
        ++calls;
        if (centre.x() >= 0.0) {
            return false;
        }
        sample.pred_class = 1;
        sample.confidence = 0.9;
        sample.vacuity = 0.2;
        sample.conflict = 0.0;
        return true;
    };
    const MapCoverage mc = measureMapCoverage(set, query);
    EXPECT_EQ(calls, 6400);
    EXPECT_EQ(mc.num_voxels, 6400u);
    EXPECT_EQ(mc.num_observed, 3200u);
    EXPECT_DOUBLE_EQ(mc.coverage, 0.5);                    // C_m
    EXPECT_NEAR(mc.mean_vacuity, 0.5 * 0.2 + 0.5 * 1.0, 1e-12);  // K, unobserved = 1
    EXPECT_NEAR(mc.mean_observed_vacuity, 0.2, 1e-12);

    // 1600 more V_obs voxels with an ignore label, never mapped: they count
    // in C_m and K, and are left out of the labelled-only variant.
    for (int ix = 0; ix < 40; ++ix) {
        for (int iy = 0; iy < 40; ++iy) {
            GtVoxel v;
            v.ix = ix;
            v.iy = iy;
            v.iz = 10;
            v.label = kIgnoreLabel;
            v.flags = kVoxelObservable;
            set.voxels.push_back(v);
        }
    }
    set.finalize();
    const MapCoverage with_ignore = measureMapCoverage(set, query);
    EXPECT_EQ(with_ignore.num_voxels, 8000u);
    EXPECT_DOUBLE_EQ(with_ignore.coverage, 3200.0 / 8000.0);
    EXPECT_NEAR(with_ignore.mean_vacuity, (3200 * 0.2 + 4800 * 1.0) / 8000.0, 1e-12);
    const MapCoverage labelled = measureMapCoverage(set, query, true);
    EXPECT_EQ(labelled.num_voxels, 6400u);
    EXPECT_DOUBLE_EQ(labelled.coverage, 0.5);
    EXPECT_NEAR(labelled.mean_vacuity, 0.6, 1e-12);

    // Nothing mapped: C_m = 0, K = 1.
    const MapCoverage none =
        measureMapCoverage(set, [](const Eigen::Vector3d&, CellSample&) { return false; });
    EXPECT_DOUBLE_EQ(none.coverage, 0.0);
    EXPECT_DOUBLE_EQ(none.mean_vacuity, 1.0);
    // Empty V_obs.
    VoxelSet empty;
    const MapCoverage e = measureMapCoverage(empty, query);
    EXPECT_EQ(e.num_voxels, 0u);
    EXPECT_DOUBLE_EQ(e.mean_vacuity, 1.0);
}

TEST(HelixSimIntegrals, CoverageRateAndEpistemicAuc) {
    const double B = 20.0;
    // Linear rise to 1 over 10 m, then the episode ends: (5 + 10) / 20.
    EXPECT_NEAR(pathAverage({0.0, 5.0, 10.0}, {0.0, 0.5, 1.0}, B, 0.0), 0.75, 1e-12);
    // Episode longer than the budget: cut at B by interpolation. y(20) = 0.5.
    EXPECT_NEAR(pathAverage({0.0, 40.0}, {0.0, 1.0}, B, 0.0), 0.25, 1e-12);
    // Samples beyond the budget are ignored.
    EXPECT_NEAR(pathAverage({0.0, 20.0, 30.0, 40.0}, {0.2, 0.4, 9.0, 9.0}, B, 0.0), 0.3, 1e-12);
    // Two frames at the same place: a jump of zero width.
    EXPECT_NEAR(pathAverage({0.0, 0.0, 10.0}, {0.2, 0.4, 0.4}, B, 0.0), 0.4, 1e-12);
    // A single frame is carried forward over the whole range.
    EXPECT_NEAR(pathAverage({0.0}, {0.37}, B, 0.0), 0.37, 1e-12);
    // First sample after the start: the initial value fills [0, L0).
    // K: 1 for 2 m, then 0.5: (2 + 9) / 20 = 0.55, EpAUC = 0.45.
    const double k_mean = pathAverage({2.0, 20.0}, {0.5, 0.5}, B, 1.0);
    EXPECT_NEAR(k_mean, 0.55, 1e-12);
    EXPECT_NEAR(1.0 - k_mean, 0.45, 1e-12);
    // No frame at all.
    EXPECT_DOUBLE_EQ(pathAverage({}, {}, B, 1.0), 1.0);
    EXPECT_DOUBLE_EQ(pathAverage({}, {}, B, 0.0), 0.0);
    // A piecewise curve against a hand sum: 0..4 m 0.1 -> 0.5, 4..12 m 0.5 ->
    // 0.7, 12..20 m carried at 0.7.
    EXPECT_NEAR(pathAverage({0.0, 4.0, 12.0}, {0.1, 0.5, 0.7}, B, 0.0),
                (0.3 * 4.0 + 0.6 * 8.0 + 0.7 * 8.0) / 20.0, 1e-12);
    // Constant curve: the average is the constant whatever the sampling.
    EXPECT_NEAR(pathAverage({0.0, 1.0, 7.5, 19.0, 25.0}, {0.6, 0.6, 0.6, 0.6, 0.6}, B, 0.0), 0.6,
                1e-12);

    const std::vector<double> length = {0.0, 4.0, 4.0, 12.0};
    const std::vector<double> value = {0.1, 0.5, 0.6, 0.8};
    EXPECT_NEAR(valueAtLength(length, value, 2.0, 0.0), 0.3, 1e-12);
    EXPECT_NEAR(valueAtLength(length, value, 4.0, 0.0), 0.6, 1e-12);  // later sample wins
    EXPECT_NEAR(valueAtLength(length, value, 8.0, 0.0), 0.7, 1e-12);
    EXPECT_NEAR(valueAtLength(length, value, 20.0, 0.0), 0.8, 1e-12);  // carried forward
    EXPECT_NEAR(valueAtLength({3.0}, {0.4}, 1.0, 0.25), 0.25, 1e-12);
    EXPECT_NEAR(firstLengthReaching(length, value, 0.3), 2.0, 1e-12);
    EXPECT_NEAR(firstLengthReaching(length, value, 0.55), 4.0, 1e-12);  // reached by the jump
    EXPECT_NEAR(firstLengthReaching(length, value, 0.7), 8.0, 1e-12);
    EXPECT_DOUBLE_EQ(firstLengthReaching(length, value, 0.9), -1.0);
    EXPECT_NEAR(firstLengthReaching(length, value, 0.05), 0.0, 1e-12);
}

TEST(HelixSimEval, ConfusionMatrixAndScoresOnAHandMadeMap) {
    // Scored: 100 floor (1), 50 wall (0), 10 chair (4). Not scored: 20 ceiling
    // (21) and 5 ignore. One mixed-label floor voxel, one voxel outside V_obs.
    VoxelSet set;
    set.resolution = 0.05;
    const uint8_t on = kVoxelConsistent | kVoxelObservable;
    addVoxels(set, 100, 0, 1, on);
    addVoxels(set, 50, 1, 0, on);
    addVoxels(set, 10, 2, 4, on);
    addVoxels(set, 20, 3, 21, on);
    addVoxels(set, 5, 4, kIgnoreLabel, on);
    addVoxels(set, 1, 5, 1, kVoxelObservable);   // not label-consistent
    addVoxels(set, 1, 6, 1, kVoxelConsistent);   // not observable
    set.finalize();

    // Map: floor 90 right, 6 called wall, 4 unobserved; wall 45 right, 5
    // called chair; chair never observed. Wrong cells carry vacuity 0.8.
    const MapQuery query = [](const Eigen::Vector3d& centre, CellSample& sample) {
        const int i = static_cast<int>(std::floor(centre.x() / 0.05));
        const int layer = static_cast<int>(std::floor(centre.z() / 0.05));
        sample.confidence = 0.95;
        sample.conflict = 0.0;
        if (layer == 0) {
            if (i >= 96) {
                return false;
            }
            sample.pred_class = i < 90 ? 1 : 0;
        } else if (layer == 1) {
            sample.pred_class = i < 45 ? 0 : 4;
        } else if (layer == 2) {
            return false;
        } else {
            sample.pred_class = 1;
        }
        const bool correct = (layer == 0 && i < 90) || (layer == 1 && i < 45);
        sample.vacuity = correct ? 0.1 : 0.8;
        return true;
    };
    const std::vector<int>& protocol = protocolClasses();
    ASSERT_EQ(protocol.size(), 19u);
    const std::set<int> scored(protocol.begin(), protocol.end());
    std::set<int> excluded;
    for (int c = 0; c < kNumSun37; ++c) {
        if (scored.count(c) == 0) {
            excluded.insert(c);
        }
    }
    EvalAccumulator acc(kNumSun37);
    VoxelEvalCounts counts;
    evaluateVoxels(set, scored, query, acc, &counts);
    EXPECT_EQ(counts.queries, 160);
    EXPECT_EQ(counts.observed, 146);
    EXPECT_EQ(counts.not_scored_class, 25);
    EXPECT_EQ(counts.not_consistent, 1);

    auto cell = [&](int gt, int pred) { return acc.confusion[gt * kNumSun37 + pred]; };
    EXPECT_EQ(cell(1, 1), 90);
    EXPECT_EQ(cell(1, 0), 6);
    EXPECT_EQ(cell(0, 0), 45);
    EXPECT_EQ(cell(0, 4), 5);
    long long total = 0;
    for (long long v : acc.confusion) {
        total += v;
    }
    EXPECT_EQ(total, 146);
    EXPECT_EQ(acc.unobserved_gt[1], 4);
    EXPECT_EQ(acc.unobserved_gt[4], 10);
    EXPECT_EQ(acc.unobserved(), 14);

    // Primary: unobserved = wrong.
    const EvalMetrics all = computeEvalMetrics(acc, true, excluded);
    EXPECT_NEAR(all.iou[1], 90.0 / 100.0, 1e-12);          // tp 90, fn 6 + 4
    EXPECT_NEAR(all.iou[0], 45.0 / 56.0, 1e-12);           // tp 45, fp 6, fn 5
    EXPECT_NEAR(all.iou[4], 0.0, 1e-12);                   // tp 0, fp 5, fn 10
    EXPECT_NEAR(all.miou_excl, (0.9 + 45.0 / 56.0 + 0.0) / 3.0, 1e-12);
    EXPECT_NEAR(all.miou, all.miou_excl, 1e-12);
    EXPECT_NEAR(all.miou_protocol, (0.9 + 45.0 / 56.0) / 19.0, 1e-12);
    EXPECT_FALSE(all.miou_protocol_complete);
    EXPECT_EQ(all.n_classes_averaged_excl, 3);
    EXPECT_EQ(all.miou_classes.size(), 19u);
    EXPECT_EQ(all.miou_missing.size(), 16u);
    EXPECT_NEAR(all.acc, 135.0 / 160.0, 1e-12);
    EXPECT_EQ(all.n_points, 160);
    EXPECT_EQ(all.n_observed, 146);
    EXPECT_EQ(all.n_unobserved, 14);

    // Secondary: observed queries only.
    const EvalMetrics obs = computeEvalMetrics(acc, false, excluded);
    EXPECT_NEAR(obs.iou[1], 90.0 / 96.0, 1e-12);
    EXPECT_NEAR(obs.iou[0], 45.0 / 56.0, 1e-12);
    EXPECT_NEAR(obs.iou[4], 0.0, 1e-12);                   // tp 0, fp 5
    EXPECT_NEAR(obs.acc, 135.0 / 146.0, 1e-12);
    EXPECT_EQ(obs.n_points, 146);

    // ECE: every confidence is 0.95 (last of 15 bins), accuracy 135 / 146.
    EXPECT_NEAR(obs.ece, std::fabs(135.0 / 146.0 - 0.95), 1e-12);
    // Brier with confidence 1 - vacuity: correct cells (1 - 0.9)^2, wrong
    // cells (0 - 0.2)^2.
    EXPECT_NEAR(obs.brier_1mu, (135 * 0.01 + 11 * 0.04) / 146.0, 1e-12);
    EXPECT_NEAR(obs.brier_maxprob, (135 * 0.0025 + 11 * 0.9025) / 146.0, 1e-12);
    // Vacuity separates wrong from right perfectly.
    EXPECT_NEAR(obs.auprc_vacuity, 1.0, 1e-12);
    EXPECT_NEAR(obs.misclass_rate, 11.0 / 146.0, 1e-12);
    EXPECT_NEAR(obs.vac_correct, 0.1, 1e-12);
    EXPECT_NEAR(obs.vac_wrong, 0.8, 1e-12);
    // Conflict is 0 everywhere: one point (recall 1, precision = error rate),
    // joined to (0, 1) by a trapezoid.
    EXPECT_NEAR(obs.auprc_conflict, 0.5 * (1.0 + 11.0 / 146.0), 1e-12);

    // The JSON has the layout pool_folds.py reads.
    JsonValue doc;
    std::string error;
    ASSERT_TRUE(parseJson(evalMetricsJson(all), doc, &error)) << error;
    const JsonValue* confusion = doc.find("confusion");
    ASSERT_NE(confusion, nullptr);
    ASSERT_EQ(confusion->size(), static_cast<std::size_t>(kNumSun37 * kNumSun37));
    EXPECT_EQ(confusion->numberAt(1 * kNumSun37 + 1), 90.0);
    EXPECT_EQ(confusion->numberAt(0 * kNumSun37 + 4), 5.0);
    const JsonValue* unobserved = doc.find("unobserved_gt");
    ASSERT_NE(unobserved, nullptr);
    ASSERT_EQ(unobserved->size(), static_cast<std::size_t>(kNumSun37));
    EXPECT_EQ(unobserved->numberAt(4), 10.0);
    ASSERT_NE(doc.find("miou_excl_unpaved"), nullptr);
    EXPECT_NEAR(doc.find("miou_excl_unpaved")->number, all.miou_excl, 1e-6);
    EXPECT_NEAR(doc.find("acc")->number, 135.0 / 160.0, 1e-6);

    // Merging two accumulators pools the counts.
    EvalAccumulator twice(kNumSun37);
    twice.merge(acc);
    twice.merge(acc);
    EXPECT_EQ(twice.confusion[1 * kNumSun37 + 1], 180);
    EXPECT_NEAR(computeEvalMetrics(twice, true, excluded).miou_excl, all.miou_excl, 1e-12);

    // Perfect separation: the step-wise average precision is 1 as well.
    EXPECT_NEAR(obs.ap_vacuity, 1.0, 1e-12);
    EXPECT_NEAR(doc.find("ap_vacuity")->number, 1.0, 1e-6);
}

// AP_vac is scikit-learn's average_precision_score: sum of (R_n - R_{n-1}) P_n
// over the thresholds, the voxels of one score at one threshold, no (0, 1)
// anchor. The old trapezoid (auprc_vacuity) is kept and shown for contrast.
TEST(HelixSimEval, AveragePrecisionIsStepWiseWithTiesPerThreshold) {
    const std::set<int> none;
    // A constant score: one threshold, recall 0 -> 1 at precision = the
    // misclassification rate. AP is the chance level; the trapezoid from
    // (0, 1) credits half of (1 + chance).
    EvalAccumulator constant(2);
    for (int i = 0; i < 80; ++i) {
        constant.addObserved(0, 0, 0.9, 0.3, 0.0);  // right
    }
    for (int i = 0; i < 20; ++i) {
        constant.addObserved(0, 1, 0.9, 0.3, 0.0);  // wrong
    }
    const EvalMetrics flat = computeEvalMetrics(constant, false, none);
    EXPECT_NEAR(flat.misclass_rate, 0.2, 1e-12);
    EXPECT_NEAR(flat.ap_vacuity, 0.2, 1e-12);
    EXPECT_NEAR(flat.auprc_vacuity, 0.5 * (1.0 + 0.2), 1e-12);

    // No ties: wrong 0.9, right 0.8, wrong 0.7, right 0.6, wrong 0.5. By hand,
    // P = 3: (1/3) * 1 + (1/3) * (2/3) + (1/3) * (3/5) = 34/45 (what
    // average_precision_score([1,0,1,0,1], [.9,.8,.7,.6,.5]) gives).
    EvalAccumulator distinct(2);
    const double vacuity[5] = {0.9, 0.8, 0.7, 0.6, 0.5};
    const bool wrong[5] = {true, false, true, false, true};
    for (int i = 0; i < 5; ++i) {
        distinct.addObserved(0, wrong[i] ? 1 : 0, 0.9, vacuity[i], 0.0);
    }
    const EvalMetrics stepwise = computeEvalMetrics(distinct, false, none);
    EXPECT_NEAR(stepwise.ap_vacuity, 34.0 / 45.0, 1e-12);
    EXPECT_NEAR(stepwise.misclass_rate, 0.6, 1e-12);
    // The trapezoid of the same points differs.
    EXPECT_GT(std::fabs(stepwise.auprc_vacuity - 34.0 / 45.0), 0.01);

    // A tie block inside a ranking: wrong 0.9; then 0.5 for one wrong and two
    // right. Thresholds 0.9 (R 1/2, P 1) and 0.5 (R 1, P 2/4):
    // AP = 1/2 + 1/2 * 1/2 = 0.75.
    EvalAccumulator tied(2);
    tied.addObserved(0, 1, 0.9, 0.9, 0.0);
    tied.addObserved(0, 1, 0.9, 0.5, 0.0);
    tied.addObserved(0, 0, 0.9, 0.5, 0.0);
    tied.addObserved(0, 0, 0.9, 0.5, 0.0);
    EXPECT_NEAR(computeEvalMetrics(tied, false, none).ap_vacuity, 0.75, 1e-12);

    // Every prediction right: no positive, no AP.
    EvalAccumulator right(2);
    right.addObserved(1, 1, 0.9, 0.2, 0.0);
    EXPECT_TRUE(std::isnan(computeEvalMetrics(right, false, none).ap_vacuity));
    EXPECT_TRUE(std::isnan(averagePrecisionFromHistogram({}, {})));
    // The histogram function itself: the highest bin is the first threshold.
    std::vector<long long> pos(kScoreBins, 0), neg(kScoreBins, 0);
    pos[kScoreBins - 1] = 1;
    neg[10] = 3;
    pos[10] = 1;
    EXPECT_NEAR(averagePrecisionFromHistogram(pos, neg), 0.5 * 1.0 + 0.5 * 2.0 / 5.0, 1e-12);
}

TEST(HelixSimConfig, YamlMatchesTheBuiltInProtocol) {
    const SimConfig d = defaultSimConfig();
    SimConfig c;
    std::string error;
    ASSERT_TRUE(loadSimConfig(sourcePath("config/helix_sim_scannet.yaml"), c, &error)) << error;
    EXPECT_EQ(c.camera.width, 212);
    EXPECT_EQ(c.camera.height, 120);
    EXPECT_DOUBLE_EQ(c.camera.hfov_deg, 87.0);
    EXPECT_DOUBLE_EQ(c.camera.vfov_deg, 58.0);
    EXPECT_DOUBLE_EQ(c.camera.range_min, 0.4);
    EXPECT_DOUBLE_EQ(c.camera.range_max, 4.5);
    EXPECT_DOUBLE_EQ(c.camera.mount_pitch_deg, 20.0);
    EXPECT_DOUBLE_EQ(c.z_flight, 1.2);
    EXPECT_DOUBLE_EQ(c.noise.sigma_base, d.noise.sigma_base);
    EXPECT_DOUBLE_EQ(c.noise.sigma_quadratic, d.noise.sigma_quadratic);
    EXPECT_DOUBLE_EQ(c.noise.dropout_probability, d.noise.dropout_probability);
    EXPECT_DOUBLE_EQ(c.noise.max_incidence_deg, d.noise.max_incidence_deg);
    EXPECT_EQ(c.noise.enabled, d.noise.enabled);
    EXPECT_EQ(c.base_config, d.base_config);
    EXPECT_EQ(c.mapper_overrides, d.mapper_overrides);
    EXPECT_DOUBLE_EQ(c.bounds_margin_xy, 12.0);
    EXPECT_DOUBLE_EQ(c.bounds_z_min, -1.0);
    EXPECT_DOUBLE_EQ(c.bounds_z_max, 4.0);
    EXPECT_EQ(c.semantic.model, "oracle");
    EXPECT_DOUBLE_EQ(c.semantic.oracle_vacuity, 0.1);
    EXPECT_DOUBLE_EQ(c.budget_path_m, 20.0);
    // The protocol amendments: a step budget that does not bind, the start
    // panorama, the no_goal stop and the max-range rays.
    EXPECT_EQ(c.budget_steps, 200);
    EXPECT_EQ(c.budget_steps, d.budget_steps);
    EXPECT_EQ(c.start_panorama_frames, 4);
    EXPECT_EQ(c.start_panorama_frames, d.start_panorama_frames);
    EXPECT_TRUE(c.no_goal_stop);
    EXPECT_EQ(c.no_goal_stop, d.no_goal_stop);
    EXPECT_TRUE(c.free_space_carve_max_range);
    EXPECT_EQ(c.free_space_carve_max_range, d.free_space_carve_max_range);
    EXPECT_DOUBLE_EQ(c.frame_spacing_m, 0.5);
    EXPECT_EQ(c.scored_classes, protocolClasses());
    EXPECT_EQ(c.scored_classes, d.scored_classes);
    EXPECT_EQ(c.coverage_lengths, d.coverage_lengths);
    EXPECT_EQ(c.val_rooms, d.val_rooms);
    EXPECT_EQ(c.hash.size(), 16u);
    EXPECT_EQ(c.base_config_path, sourcePath("config/benchmark_scannet.yaml"));

    // Shared layers and the planner sections.
    EXPECT_DOUBLE_EQ(c.drift_q_xy, 0.0125);
    EXPECT_DOUBLE_EQ(c.drift_q_xy, d.drift_q_xy);
    EXPECT_DOUBLE_EQ(c.drift_q_psi_per_q_xy, d.drift_q_psi_per_q_xy);
    EXPECT_NEAR(c.driftQPsi(), 3e-4 * 0.0125 / 0.01, 1e-15);
    EXPECT_DOUBLE_EQ(c.free_space_resolution, 0.1);
    // Pixels without a depth return carve nothing; one target memory for all.
    EXPECT_FALSE(c.free_space_carve_no_return);
    EXPECT_EQ(c.free_space_carve_no_return, d.free_space_carve_no_return);
    EXPECT_DOUBLE_EQ(c.target_memory_radius, 0.5);
    EXPECT_DOUBLE_EQ(c.target_memory_radius, d.target_memory_radius);
    EXPECT_EQ(c.target_memory_max_attempts, 2);
    EXPECT_EQ(c.target_memory_max_attempts, d.target_memory_max_attempts);
    EXPECT_TRUE(c.objects_enabled);
    EXPECT_EQ(c.objects_base_config, d.objects_base_config);
    EXPECT_EQ(c.objects_config_path, sourcePath("config/helix_objects.yaml"));
    EXPECT_EQ(c.helix_params, d.helix_params);
    EXPECT_EQ(c.helix_params_path, sourcePath("config/helix_params.yaml"));
    EXPECT_TRUE(c.helix_overrides.empty());
    const auto canonical = [](const KeyValueList& list) {
        KeyValueList out;
        for (const auto& kv : list) {
            YAML::Emitter value;
            value.SetSeqFormat(YAML::Flow);
            value << YAML::Load(kv.second);
            out.emplace_back(kv.first, value.c_str());
        }
        return out;
    };
    EXPECT_EQ(canonical(c.objects_overrides), canonical(d.objects_overrides));
    EXPECT_EQ(canonical(c.helix_forced), canonical(d.helix_forced));
    EXPECT_EQ(protocolTaskRelevance().size(), 37u);
    EXPECT_EQ(protocolObjectClasses().size(), 20u);

    EXPECT_EQ(splitOfScan(c, "scene0019_00"), "VAL");
    EXPECT_EQ(splitOfScan(c, "scene0426_02"), "VAL");
    EXPECT_EQ(splitOfScan(c, "scene0549_01"), "VAL");
    EXPECT_EQ(splitOfScan(c, "scene0568_00"), "TEST");
    EXPECT_EQ(splitOfScan(c, "scene0217_00"), "TEST");

    // The same bytes give the same hash; a typo is an error.
    SimConfig again;
    ASSERT_TRUE(loadSimConfig(sourcePath("config/helix_sim_scannet.yaml"), again, &error));
    EXPECT_EQ(again.hash, c.hash);
    TempDir tmp;
    writeText(tmp.path + "/benchmark_scannet.yaml", "map:\n  resolution: 0.05\n");
    writeText(tmp.path + "/typo.yaml", "camera:\n  widht: 100\n");
    EXPECT_FALSE(loadSimConfig(tmp.path + "/typo.yaml", again, &error));
    EXPECT_NE(error.find("camera.widht"), std::string::npos);
    writeText(tmp.path + "/other.yaml", "budget:\n  path_length_m: 10.0\n");
    ASSERT_TRUE(loadSimConfig(tmp.path + "/other.yaml", again, &error)) << error;
    EXPECT_DOUBLE_EQ(again.budget_path_m, 10.0);
    EXPECT_NE(again.hash, c.hash);
    // The new keys are read, and a typo or a bad value in them is an error.
    writeText(tmp.path + "/old.yaml",
              "sim:\n  free_space:\n    carve_no_return: true\n"
              "  target_memory:\n    radius: 0.8\n    max_attempts: 0\n");
    ASSERT_TRUE(loadSimConfig(tmp.path + "/old.yaml", again, &error)) << error;
    EXPECT_TRUE(again.free_space_carve_no_return);
    EXPECT_DOUBLE_EQ(again.target_memory_radius, 0.8);
    EXPECT_EQ(again.target_memory_max_attempts, 0);
    writeText(tmp.path + "/typo2.yaml", "sim:\n  target_memory:\n    attempts: 2\n");
    EXPECT_FALSE(loadSimConfig(tmp.path + "/typo2.yaml", again, &error));
    EXPECT_NE(error.find("sim.target_memory.attempts"), std::string::npos);
    writeText(tmp.path + "/typo3.yaml", "sim:\n  free_space:\n    carve: false\n");
    EXPECT_FALSE(loadSimConfig(tmp.path + "/typo3.yaml", again, &error));
    writeText(tmp.path + "/bad.yaml", "sim:\n  target_memory:\n    max_attempts: -1\n");
    EXPECT_FALSE(loadSimConfig(tmp.path + "/bad.yaml", again, &error));
    // The amendment keys switch back to the behaviour before them.
    writeText(tmp.path + "/before.yaml",
              "budget:\n  max_steps: 30\nepisode:\n  start_panorama_frames: 1\n"
              "  no_goal_stop: false\nsim:\n  free_space:\n    carve_max_range: false\n");
    ASSERT_TRUE(loadSimConfig(tmp.path + "/before.yaml", again, &error)) << error;
    EXPECT_EQ(again.budget_steps, 30);
    EXPECT_EQ(again.start_panorama_frames, 1);
    EXPECT_FALSE(again.no_goal_stop);
    EXPECT_FALSE(again.free_space_carve_max_range);
    EXPECT_EQ(executorConfigFrom(again).start_panorama_frames, 1);
    writeText(tmp.path + "/typo4.yaml", "episode:\n  panorama_frames: 4\n");
    EXPECT_FALSE(loadSimConfig(tmp.path + "/typo4.yaml", again, &error));
    EXPECT_NE(error.find("episode.panorama_frames"), std::string::npos);
    writeText(tmp.path + "/bad2.yaml", "episode:\n  start_panorama_frames: 0\n");
    EXPECT_FALSE(loadSimConfig(tmp.path + "/bad2.yaml", again, &error));
    EXPECT_EQ(fnv1a64(""), 0xcbf29ce484222325ULL);
    EXPECT_EQ(hex64(fnv1a64("a")), "af63dc4c8601ec8c");  // FNV-1a 64 test vector
}

TEST(HelixSimMapper, ProtocolOverridesAndBounds) {
    const MapperSettings settings = protocolMapperSettings();
    const hesfm::HESFMConfig& cfg = settings.config;
    EXPECT_TRUE(cfg.uncertainty.use_evidential);
    EXPECT_FALSE(cfg.uncertainty.use_coherence);
    EXPECT_FALSE(cfg.uncertainty.use_geometric);
    EXPECT_FALSE(cfg.uncertainty.use_temporal);
    EXPECT_EQ(cfg.uncertainty.numEnabledSources(), 1);
    EXPECT_DOUBLE_EQ(cfg.map.evidential_ema_decay, 0.9);
    EXPECT_DOUBLE_EQ(cfg.map.resolution, 0.05);
    EXPECT_TRUE(cfg.functional.enable);
    EXPECT_EQ(cfg.functional.traversable_classes, (std::set<int>{1, 19}));
    EXPECT_EQ(cfg.functional.obstacle_classes.size(), 35u);
    EXPECT_EQ(cfg.functional.obstacle_classes.count(1), 0u);
    EXPECT_EQ(cfg.functional.obstacle_classes.count(19), 0u);
    EXPECT_EQ(cfg.map.num_classes, kNumSun37);
    EXPECT_EQ(cfg.primitive.num_classes, kNumSun37);
    EXPECT_DOUBLE_EQ(cfg.map.prior_prob, 1.0 / kNumSun37);
    // Inherited from the base file, as hesfm_benchmark reads them.
    EXPECT_DOUBLE_EQ(settings.drop_top_uncertain_pct, 0.10);
    EXPECT_EQ(cfg.map.max_cells, 20000000u);
    EXPECT_EQ(cfg.primitive.random_seed, 42);
    EXPECT_TRUE(cfg.primitive.class_partitioned);

    // An unknown key is refused; the gate has its own pseudo key.
    hesfm::HESFMConfig scratch;
    std::string error;
    EXPECT_FALSE(applyMapperOverride(scratch, "map.no_such_key", "1", error));
    EXPECT_FALSE(applyMapperOverride(scratch, "functional.enable", "maybe", error));
    EXPECT_TRUE(applyMapperOverride(scratch, "functional.obstacle_classes", "[0, 2,3]", error));
    EXPECT_EQ(scratch.functional.obstacle_classes, (std::set<int>{0, 2, 3}));
    MapperSettings gated;
    ASSERT_TRUE(loadMapperSettings(sourcePath("config/benchmark_scannet.yaml"),
                                   {{"benchmark.drop_top_uncertain_pct", "0"}}, kNumSun37, gated,
                                   &error))
        << error;
    EXPECT_DOUBLE_EQ(gated.drop_top_uncertain_pct, 0.0);
    EXPECT_FALSE(loadMapperSettings(sourcePath("config/benchmark_scannet.yaml"),
                                    {{"kernel.typo", "1"}}, kNumSun37, gated, &error));

    // Start-centred bounds are snapped outwards to the 0.05 m lattice.
    const MapBounds b =
        startCentredBounds(Eigen::Vector3d(0.0432, -0.0187, 1.2766), 12.0, -1.0, 4.0, 0.05);
    EXPECT_NEAR(b.origin.x(), -12.0, 1e-9);
    EXPECT_NEAR(b.origin.y(), -12.05, 1e-9);
    EXPECT_NEAR(b.origin.z(), -1.0, 1e-9);
    EXPECT_NEAR(b.size.x(), 24.05, 1e-9);
    EXPECT_NEAR(b.size.y(), 24.05, 1e-9);
    EXPECT_NEAR(b.size.z(), 5.0, 1e-9);
    for (int k = 0; k < 3; ++k) {
        EXPECT_NEAR(std::remainder(b.origin[k], 0.05), 0.0, 1e-9);
    }

    // hesfm_benchmark's rule: bounding box of points and origins plus margin.
    MapperFrame frame;
    frame.origin = {{1.0f, 2.0f, 3.0f}};
    frame.xyz = {0.0f, 0.5f, -1.0f, 4.0f, 2.5f, 0.25f};
    frame.gt = {0, 0};
    FrameBoundsAccumulator accumulator;
    EXPECT_TRUE(accumulator.empty());
    accumulator.add(frame);
    const MapBounds fb = accumulator.bounds(2.0);
    EXPECT_DOUBLE_EQ(fb.origin.x(), -2.0);
    EXPECT_DOUBLE_EQ(fb.origin.y(), -1.5);
    EXPECT_DOUBLE_EQ(fb.origin.z(), -3.0);
    EXPECT_DOUBLE_EQ(fb.size.x(), 8.0);
    EXPECT_DOUBLE_EQ(fb.size.y(), 6.0);
    EXPECT_DOUBLE_EQ(fb.size.z(), 8.0);
}

TEST(HelixSimMapper, BuildPointsFollowsTheBenchmarkConvention) {
    MapperFrame frame;
    frame.timestamp = 2.5;
    frame.origin = {{0.0f, 0.0f, 1.0f}};
    frame.xyz = {3.0f, 0.0f, 1.0f, std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f,
                 0.0f, 4.0f, 1.0f};
    for (int p = 0; p < 3; ++p) {
        for (int c = 0; c < kNumSun37; ++c) {
            frame.alpha.push_back(c == (p == 0 ? 1 : 5) ? 334.0f : 1.0f);
        }
    }
    frame.alpha[2 * kNumSun37 + 7] = 0.5f;  // below the Dirichlet floor: counted as 1
    frame.gt = {1, 5, 5};
    frame.rgb = {10, 20, 30, 0, 0, 0, 40, 50, 60};
    std::vector<hesfm::SemanticPoint> points;
    hesfm::Vector3d origin;
    MapperAdapter::buildPoints(frame, {1, 19}, points, origin);
    ASSERT_EQ(points.size(), 2u);  // the non-finite point is dropped
    EXPECT_DOUBLE_EQ(origin.z(), 1.0);
    EXPECT_EQ(points[0].semantic_class, 1);
    EXPECT_FLOAT_EQ(points[0].semantic_confidence, 334.0f / 370.0f);
    EXPECT_DOUBLE_EQ(points[0].uncertainty_semantic, 0.1);       // C / S
    EXPECT_DOUBLE_EQ(points[0].uncertainty_total, 0.1);
    ASSERT_EQ(points[0].evidence.size(), static_cast<std::size_t>(kNumSun37));
    EXPECT_DOUBLE_EQ(points[0].evidence[1], 333.0);              // alpha - 1
    EXPECT_DOUBLE_EQ(points[0].evidence[0], 0.0);
    EXPECT_DOUBLE_EQ(points[0].depth, 3.0);
    EXPECT_TRUE(points[0].is_traversable);
    EXPECT_EQ(points[0].r, 10);
    EXPECT_DOUBLE_EQ(points[0].timestamp, 2.5);
    EXPECT_EQ(points[1].semantic_class, 5);
    EXPECT_FALSE(points[1].is_traversable);
    EXPECT_DOUBLE_EQ(points[1].uncertainty_semantic, 0.1);       // the 0.5 counts as 1
    EXPECT_DOUBLE_EQ(points[1].evidence[7], 0.0);
    EXPECT_DOUBLE_EQ(points[1].depth, 4.0);
    EXPECT_EQ(points[1].b, 60);
}

// HelixCell::num_obs is the number of frames that updated a cell. The mapper's
// own observation_count is incremented once per primitive whose kernel reaches
// the cell, several times per frame, so the adapter counts the frames itself.
TEST(HelixSimMapper, NumObsCountsFramesNotKernelUpdates) {
    const Scene room = makeRoom(Eigen::Vector3f(-1.98f, -1.48f, 0.02f), Eigen::Vector3f(2.02f, 1.52f, 2.52f));
    Bvh bvh;
    bvh.build(room.vertices, room.faces);
    std::vector<SurfaceSample> samples;
    sampleSurface(room, 0.02, 11, samples);
    VoxelSet voxels;
    buildGtVoxels(samples, 0.05, 0.9, voxels);
    SimConfig config = defaultSimConfig();
    config.camera.width = 106;
    config.camera.height = 60;
    const MapperSettings settings = protocolMapperSettings();
    const Renderer renderer(room, bvh, config.camera);
    const MapBounds bounds = startCentredBounds(Eigen::Vector3d(0.0, 0.0, 1.2), config.bounds_margin_xy,
                                                config.bounds_z_min, config.bounds_z_max, 0.05);
    OracleModel model(0.1);
    Episode episode(config, settings, room, voxels, model, bounds, 3);
    const auto histogramSum = [](const std::array<std::size_t, MapSnapshot::kObsBins>& hist) {
        std::size_t sum = 0;
        for (std::size_t n : hist) {
            sum += n;
        }
        return sum;
    };
    const auto print = [](const char* what, const MapSnapshot& snap) {
        std::printf("  %s: %zu cells, num_obs hist [", what, snap.num_cells);
        for (std::size_t n : snap.num_obs_hist) {
            std::printf(" %zu", n);
        }
        std::printf(" ], mapper observation_count hist [");
        for (std::size_t n : snap.mapper_obs_hist) {
            std::printf(" %zu", n);
        }
        std::printf(" ] max %lld\n", snap.mapper_obs_max);
    };

    // ---- one frame: every cell was updated by exactly one frame ----
    episode.observe(renderer, makeBodyPose(0.0, 0.0, 1.2, 0.0), 0.0, 0.0, 0, 0);
    const MapSnapshot& snap = episode.snapshot();
    print("after 1 frame ", snap);
    ASSERT_GT(snap.num_cells, 1000u);
    for (const auto& kv : snap.view.cells()) {
        ASSERT_EQ(kv.second.num_obs, 1);
        ASSERT_EQ(episode.mapper().frameCount(kv.first), 1);
    }
    EXPECT_EQ(snap.num_obs_hist[1], snap.num_cells);
    EXPECT_EQ(snap.num_obs_max, 1);
    EXPECT_EQ(snap.num_obs_sum, static_cast<long long>(snap.num_cells));
    EXPECT_EQ(histogramSum(snap.num_obs_hist), snap.num_cells);
    EXPECT_EQ(histogramSum(snap.mapper_obs_hist), snap.num_cells);
    // The mapper's counter is already above 1 in most cells: it counts the
    // kernel updates of one frame, not the frame.
    EXPECT_GT(snap.mapper_obs_max, 1);
    EXPECT_EQ(snap.mapper_obs_hist[0], 0u);
    EXPECT_GT(snap.num_cells - snap.mapper_obs_hist[1], snap.num_cells / 2);
    EXPECT_GT(2 * snap.mapper_obs_sum, 3 * snap.num_obs_sum);
    const std::size_t cells_one = snap.num_cells;
    const long long mapper_sum_one = snap.mapper_obs_sum;

    // ---- the same view again: the cells seen twice have 2 ----
    episode.observe(renderer, makeBodyPose(0.0, 0.0, 1.2, 0.0), 0.0, 2.0, 1, 0);
    print("after 2 frames", snap);
    EXPECT_EQ(snap.num_obs_max, 2);
    EXPECT_EQ(snap.num_obs_hist[0], 0u);
    EXPECT_GT(snap.num_obs_hist[2], cells_one / 2);
    EXPECT_EQ(snap.num_obs_hist[1] + snap.num_obs_hist[2], snap.num_cells);
    EXPECT_GT(snap.mapper_obs_sum, mapper_sum_one);

    // ---- the opposite wall: new cells start at 1, the old ones keep theirs ----
    const std::size_t twice = snap.num_obs_hist[2];
    episode.observe(renderer, makeBodyPose(0.0, 0.0, 1.2, kPi), 0.0, 4.0, 2, 0);
    print("after 3 frames", snap);
    EXPECT_GT(snap.num_cells, cells_one + 1000);
    EXPECT_LE(snap.num_obs_max, 3);
    EXPECT_GE(snap.num_obs_hist[2] + snap.num_obs_hist[3], twice);
    EXPECT_EQ(histogramSum(snap.num_obs_hist), snap.num_cells);
    for (const auto& kv : snap.view.cells()) {
        ASSERT_GE(kv.second.num_obs, 1);
        ASSERT_LE(kv.second.num_obs, 3);
        ASSERT_EQ(kv.second.num_obs, episode.mapper().frameCount(kv.first));
    }
    EXPECT_EQ(episode.mapper().frameCount(snap.view.keyOf(Eigen::Vector3d(50.0, 50.0, 50.0))), 0);

    // The log line parses and repeats the numbers.
    JsonValue parsed;
    std::string error;
    ASSERT_TRUE(parseJson(observationCountJson(snap), parsed, &error)) << error;
    EXPECT_EQ(parsed.find("cells")->number, static_cast<double>(snap.num_cells));
    EXPECT_EQ(parsed.find("num_obs")->find("max")->number, static_cast<double>(snap.num_obs_max));
    ASSERT_EQ(parsed.find("num_obs")->find("hist")->size(), MapSnapshot::kObsBins);
    EXPECT_EQ(parsed.find("num_obs")->find("hist")->numberAt(1),
              static_cast<double>(snap.num_obs_hist[1]));
    EXPECT_EQ(parsed.find("mapper_observation_count")->find("max")->number,
              static_cast<double>(snap.mapper_obs_max));

    // Counting frames changes nothing in the map: a second episode whose
    // snapshot is never taken gives the same cells.
    OracleModel model_b(0.1);
    Episode other(config, settings, room, voxels, model_b, bounds, 3);
    other.setSnapshotEachStep(false);
    other.observe(renderer, makeBodyPose(0.0, 0.0, 1.2, 0.0), 0.0, 0.0, 0, 0);
    other.observe(renderer, makeBodyPose(0.0, 0.0, 1.2, 0.0), 0.0, 2.0, 1, 0);
    other.observe(renderer, makeBodyPose(0.0, 0.0, 1.2, kPi), 0.0, 4.0, 2, 0);
    other.refreshSnapshot();
    ASSERT_EQ(other.snapshot().num_cells, snap.num_cells);
    EXPECT_EQ(other.snapshot().vacuity_sum, snap.vacuity_sum);
    EXPECT_EQ(other.snapshot().num_obs_hist, snap.num_obs_hist);
    EXPECT_EQ(other.snapshot().mapper_obs_hist, snap.mapper_obs_hist);
}

/// Every value of the two map copies is the same, bit by bit.
void expectSameSnapshot(const MapSnapshot& a, const MapSnapshot& b) {
    ASSERT_EQ(a.view.size(), b.view.size());
    ASSERT_EQ(a.entropy.size(), b.entropy.size());
    ASSERT_EQ(a.class_top3.size(), b.class_top3.size());
    for (const auto& kv : b.view.cells()) {
        const hesfm::HelixCell* cell = a.view.at(kv.first);
        ASSERT_NE(cell, nullptr);
        ASSERT_EQ(cell->pred_class, kv.second.pred_class);
        ASSERT_EQ(cell->confidence, kv.second.confidence);
        ASSERT_EQ(cell->vacuity, kv.second.vacuity);
        ASSERT_EQ(cell->conflict, kv.second.conflict);
        ASSERT_EQ(cell->nav_cost, kv.second.nav_cost);
        ASSERT_EQ(cell->entropy, kv.second.entropy);
        ASSERT_EQ(cell->num_obs, kv.second.num_obs);
        ASSERT_EQ(cell->view_mask, kv.second.view_mask);
        ASSERT_EQ(a.entropyAt(kv.first), b.entropyAt(kv.first));
        const MapSnapshot::ClassTop3* ta = a.classTop3At(kv.first);
        const MapSnapshot::ClassTop3* tb = b.classTop3At(kv.first);
        ASSERT_NE(ta, nullptr);
        ASSERT_NE(tb, nullptr);
        for (int i = 0; i < 3; ++i) {
            ASSERT_EQ(ta->cls[i], tb->cls[i]);
            ASSERT_EQ(ta->p[i], tb->p[i]);
        }
    }
    EXPECT_EQ(a.num_cells, b.num_cells);
    EXPECT_EQ(a.vacuity_sum, b.vacuity_sum);
    EXPECT_EQ(a.entropy_sum, b.entropy_sum);
    EXPECT_EQ(a.num_high_vacuity, b.num_high_vacuity);
    EXPECT_EQ(a.num_lethal, b.num_lethal);
    EXPECT_EQ(a.num_free, b.num_free);
    EXPECT_EQ(a.num_obs_hist, b.num_obs_hist);
    EXPECT_EQ(a.mapper_obs_hist, b.mapper_obs_hist);
    EXPECT_EQ(a.num_obs_max, b.num_obs_max);
    EXPECT_EQ(a.num_obs_sum, b.num_obs_sum);
    EXPECT_EQ(a.mapper_obs_max, b.mapper_obs_max);
    EXPECT_EQ(a.mapper_obs_sum, b.mapper_obs_sum);
    EXPECT_EQ(a.view.totalVacuity(), b.view.totalVacuity());
    for (int c = 0; c < 40; ++c) {
        EXPECT_EQ(a.view.classFrequency(c), b.view.classFrequency(c));
    }
}

TEST(HelixSimMapper, SnapshotUpdateEqualsANewSnapshot) {
    const Scene room = makeRoom(Eigen::Vector3f(-1.98f, -1.48f, 0.02f), Eigen::Vector3f(2.02f, 1.52f, 2.52f));
    Bvh bvh;
    bvh.build(room.vertices, room.faces);
    std::vector<SurfaceSample> samples;
    sampleSurface(room, 0.02, 11, samples);
    VoxelSet voxels;
    buildGtVoxels(samples, 0.05, 0.9, voxels);
    for (GtVoxel& v : voxels.voxels) {
        v.flags |= kVoxelObservable;  // V_obs = V_gt in this test
    }
    SimConfig config = defaultSimConfig();
    config.camera.width = 106;
    config.camera.height = 60;
    const MapperSettings settings = protocolMapperSettings();
    const Renderer renderer(room, bvh, config.camera);
    const MapBounds bounds = startCentredBounds(Eigen::Vector3d(0.0, 0.0, 1.2), config.bounds_margin_xy,
                                                config.bounds_z_min, config.bounds_z_max, 0.05);
    const double yaw[] = {0.0, 0.4, 0.4, kPi, 0.2};

    // The same frames in two episodes. One updates its copy after every
    // frame, the other builds a new copy every time.
    OracleModel model(0.1);
    OracleModel other_model(0.1);
    Episode updated(config, settings, room, voxels, model, bounds, 3);
    Episode other(config, settings, room, voxels, other_model, bounds, 3);
    other.setSnapshotEachStep(false);
    for (int k = 0; k < 5; ++k) {
        const Eigen::Isometry3d pose = makeBodyPose(0.1 * k, 0.0, 1.2, yaw[k]);
        const StepRecord record = updated.observe(renderer, pose, 0.1 * k, 2.0 * k, k, 0);
        other.observe(renderer, pose, 0.1 * k, 2.0 * k, k, 0);
        const MapSnapshot& snap = updated.snapshot();
        MapSnapshot fresh(0.05);
        other.mapper().snapshot(fresh);
        std::printf("  after %d frames: %zu cells, %zu written\n", k + 1, snap.num_cells,
                    snap.cells_written);
        EXPECT_EQ(fresh.cells_written, fresh.num_cells);
        if (k > 0) {
            EXPECT_LT(snap.cells_written, snap.num_cells);
        }
        expectSameSnapshot(snap, fresh);

        // The coverage of the map, counted from the changed cells only.
        const MapCoverage all = measureMapCoverage(voxels, semanticMapQuery(updated.mapper().map()));
        EXPECT_GT(all.num_observed, 0u);
        EXPECT_EQ(record.c_m, all.coverage);
        EXPECT_EQ(record.k, all.mean_vacuity);
        EXPECT_EQ(record.mean_observed_vacuity, all.mean_observed_vacuity);
    }

    // A call with nothing new writes nothing and keeps the values.
    const double before = updated.snapshot().vacuity_sum;
    updated.refreshSnapshot();
    EXPECT_EQ(updated.snapshot().cells_written, 0u);
    EXPECT_EQ(updated.snapshot().vacuity_sum, before);
}

TEST(HelixSimReplay, CameraFrameAndPathLength) {
    // Camera looking along world +x: x_cam (right) = -y, y_cam (down) = -z,
    // z_cam (forward) = +x. The sensor frame is then the world frame.
    Eigen::Matrix4d camera = Eigen::Matrix4d::Identity();
    camera.block<3, 1>(0, 0) = Eigen::Vector3d(0.0, -1.0, 0.0);
    camera.block<3, 1>(0, 1) = Eigen::Vector3d(0.0, 0.0, -1.0);
    camera.block<3, 1>(0, 2) = Eigen::Vector3d(1.0, 0.0, 0.0);
    camera.block<3, 1>(0, 3) = Eigen::Vector3d(0.5, -0.25, 1.4);
    const Eigen::Isometry3d pose = sensorPoseFromCamera(camera);
    EXPECT_NEAR((pose.linear() - Eigen::Matrix3d::Identity()).norm(), 0.0, 1e-12);
    EXPECT_NEAR((pose.translation() - Eigen::Vector3d(0.5, -0.25, 1.4)).norm(), 0.0, 1e-12);

    // Pitched 30 deg down and slightly non-orthonormal (9 printed digits).
    const double p = 30.0 * kDeg;
    camera.block<3, 1>(0, 2) = Eigen::Vector3d(std::cos(p), 0.0, -std::sin(p)) * 1.0000004;
    camera.block<3, 1>(0, 1) = Eigen::Vector3d(-std::sin(p), 0.0, -std::cos(p));
    const Eigen::Isometry3d down = sensorPoseFromCamera(camera);
    EXPECT_NEAR((down.linear() * down.linear().transpose() - Eigen::Matrix3d::Identity()).norm(),
                0.0, 1e-12);
    EXPECT_NEAR(down.linear().determinant(), 1.0, 1e-12);
    EXPECT_NEAR(-std::asin(down.linear()(2, 0)), p, 1e-6);  // boresight pitch
    // The rendered centre pixel looks along the real optical axis.
    CameraModel model;
    model.mount_pitch_deg = 0.0;
    const Eigen::Vector3d centre_ray = model.pixelRayWorld(down, model.cx(), model.cy());
    EXPECT_NEAR((centre_ray - Eigen::Vector3d(std::cos(p), 0.0, -std::sin(p))).norm(), 0.0, 1e-6);
    // Image "up" (smaller v) is the real camera's -y axis.
    const Eigen::Vector3d up_ray = model.pixelRayWorld(down, model.cx(), model.cy() - 10.0);
    EXPECT_GT(up_ray.dot(-camera.block<3, 1>(0, 1)), 0.0);
    // Image "right" (larger u) is the real camera's +x axis.
    const Eigen::Vector3d right_ray = model.pixelRayWorld(down, model.cx() + 10.0, model.cy());
    EXPECT_GT(right_ray.dot(camera.block<3, 1>(0, 0)), 0.0);

    // Poses 1 m apart along x, frames 0, 10, 20, ...
    std::vector<RealPose> poses;
    for (int i = 0; i < 8; ++i) {
        RealPose rp;
        rp.frame_index = 10 * i;
        rp.camera_to_world = camera;
        rp.camera_to_world(0, 3) = 1.0 * i;
        poses.push_back(rp);
    }
    const ReplayPlan all = planReplay(poses, 1, 0.0, 0, 30.0);
    ASSERT_EQ(all.frames.size(), 8u);
    EXPECT_EQ(all.stop_reason, "trajectory_end");
    EXPECT_NEAR(all.full_path_length, 7.0, 1e-12);
    EXPECT_NEAR(all.frames[3].path_length, 3.0, 1e-12);
    EXPECT_NEAR(all.frames[3].sim_time, 1.0, 1e-12);  // 30 frames at 30 Hz
    EXPECT_EQ(all.frames[3].source_frame, 30);

    // Budget 4.5 m: frames at 0..4 m stay, the full length is still reported.
    const ReplayPlan cut = planReplay(poses, 1, 4.5, 0, 30.0);
    ASSERT_EQ(cut.frames.size(), 5u);
    EXPECT_EQ(cut.stop_reason, "budget_path");
    EXPECT_NEAR(cut.frames.back().path_length, 4.0, 1e-12);
    EXPECT_NEAR(cut.full_path_length, 7.0, 1e-12);
    EXPECT_EQ(cut.poses_selected, 8);
    // A frame exactly on the budget is kept.
    EXPECT_EQ(planReplay(poses, 1, 4.0, 0, 30.0).frames.size(), 5u);

    // Stride 2: path length between the replayed centres only.
    const ReplayPlan stride = planReplay(poses, 2, 0.0, 0, 30.0);
    ASSERT_EQ(stride.frames.size(), 4u);
    EXPECT_NEAR(stride.frames[1].path_length, 2.0, 1e-12);
    EXPECT_EQ(stride.frames[1].source_frame, 20);
    const ReplayPlan limited = planReplay(poses, 1, 0.0, 3, 30.0);
    EXPECT_EQ(limited.frames.size(), 3u);
    EXPECT_EQ(limited.stop_reason, "max_frames");
}

TEST(HelixSimEpisode, BoxRoomEndToEnd) {
    // Closed room, oracle semantics, the real mapper with the protocol
    // overrides. A quarter-resolution camera keeps the test fast.
    const Scene room = makeRoom(Eigen::Vector3f(-1.98f, -1.48f, 0.02f), Eigen::Vector3f(2.02f, 1.52f, 2.52f));
    Bvh bvh;
    bvh.build(room.vertices, room.faces);
    std::vector<SurfaceSample> samples;
    sampleSurface(room, 0.01, 11, samples);
    VoxelSet voxels;
    buildGtVoxels(samples, 0.05, 0.9, voxels);
    for (auto& v : voxels.voxels) {
        v.flags |= kVoxelObservable;  // V_obs = V_gt in this test
    }

    SimConfig config = defaultSimConfig();
    config.camera.width = 106;
    config.camera.height = 60;
    const MapperSettings settings = protocolMapperSettings();
    const Renderer renderer(room, bvh, config.camera);
    const MapBounds bounds = startCentredBounds(Eigen::Vector3d(0.0, 0.0, 1.2), config.bounds_margin_xy,
                                                config.bounds_z_min, config.bounds_z_max, 0.05);
    const double lengths[4] = {0.0, 5.0, 10.0, 30.0};

    auto run = [&](uint64_t seed, std::vector<std::string>& lines, EpisodeResult& result,
                   std::size_t& entropy_cells, bool& aligned) {
        OracleModel model(0.1);
        Episode episode(config, settings, room, voxels, model, bounds, seed);
        for (int i = 0; i < 4; ++i) {
            const StepRecord& rec =
                episode.observe(renderer, makeBodyPose(0.0, 0.0, 1.2, i * kPi / 2.0), lengths[i],
                                2.0 * i, i, 0);
            lines.push_back(withoutVolatile(stepJson(rec)));
        }
        result = episode.finish();
        const MapSnapshot& snap = episode.snapshot();
        entropy_cells = snap.entropy.size();
        aligned = true;
        for (const auto& kv : snap.view.cells()) {
            // Every view cell has an entropy in [0, 1].
            const float h = snap.entropyAt(kv.first);
            aligned = aligned && snap.entropy.count(kv.first) == 1 && h >= 0.0f && h <= 1.0f;
        }
        EXPECT_FLOAT_EQ(snap.entropyAt(Eigen::Vector3d(50.0, 50.0, 50.0)), 1.0f);
        EXPECT_EQ(snap.num_cells, snap.view.size());
        EXPECT_GT(snap.num_lethal, 0u);  // walls are obstacles
        EXPECT_GT(snap.num_free, 0u);    // the floor is traversable
        EXPECT_NEAR(snap.vacuity_sum, snap.view.totalVacuity(), 1e-6 * snap.num_cells);
        // The most confident cell is less entropic than the average cell.
        MapSnapshot::Key best_key;
        float best_confidence = -1.0f;
        for (const auto& kv : snap.view.cells()) {
            if (kv.second.confidence > best_confidence) {
                best_confidence = kv.second.confidence;
                best_key = kv.first;
            }
        }
        const double mean_entropy = snap.entropy_sum / snap.num_cells;
        EXPECT_GT(mean_entropy, 0.0);
        EXPECT_LE(mean_entropy, 1.0);
        EXPECT_LT(snap.entropyAt(best_key), mean_entropy);
        EXPECT_EQ(episode.steps().size(), 4u);
        EXPECT_EQ(episode.coverage().numHit(), result.num_hit);
    };

    std::vector<std::string> lines_a, lines_b, lines_c;
    EpisodeResult a, b, c;
    std::size_t entropy_a = 0, entropy_b = 0, entropy_c = 0;
    bool aligned_a = false, aligned_b = false, aligned_c = false;
    run(3, lines_a, a, entropy_a, aligned_a);
    run(3, lines_b, b, entropy_b, aligned_b);
    run(4, lines_c, c, entropy_c, aligned_c);

    // ---- coverage ----
    EXPECT_EQ(a.frames, 4);
    EXPECT_EQ(a.num_observable, voxels.size());
    EXPECT_NEAR(a.c_s, static_cast<double>(a.num_hit) / voxels.size(), 1e-12);
    EXPECT_GT(a.c_s, 0.3);
    EXPECT_LT(a.c_s, 0.95);  // the ceiling and the floor under the camera stay unseen
    EXPECT_GT(a.c_m, 0.3);
    EXPECT_LE(a.c_m, 1.0);
    // ---- vacuity: every observed cell carries the oracle's 0.1 ----
    EXPECT_NEAR(a.mean_observed_vacuity, 0.1, 1e-6);
    EXPECT_NEAR(a.k, 1.0 - 0.9 * a.c_m, 1e-6);
    // No ignore surface in this room: the labelled-only variant is the same.
    EXPECT_EQ(a.num_observable_labelled, a.num_observable);
    EXPECT_NEAR(a.c_m_labelled, a.c_m, 1e-12);
    EXPECT_NEAR(a.k_labelled, a.k, 1e-12);
    // ---- the planner view agrees with the map ----
    EXPECT_TRUE(a.snapshot_matches);
    EXPECT_NEAR(a.c_m_snapshot, a.c_m, 1e-12);
    EXPECT_NEAR(a.k_snapshot, a.k, 1e-6);
    EXPECT_TRUE(aligned_a);
    EXPECT_EQ(entropy_a, a.observed_cells);
    EXPECT_EQ(a.observed_cells, a.cells);
    // ---- integrals from the step values, by hand ----
    JsonValue s0, s1, s2, s3;
    ASSERT_TRUE(parseJson(lines_a[0], s0));
    ASSERT_TRUE(parseJson(lines_a[1], s1));
    ASSERT_TRUE(parseJson(lines_a[2], s2));
    ASSERT_TRUE(parseJson(lines_a[3], s3));
    auto num = [](const JsonValue& v, const char* key) { return v.find(key)->number; };
    const double cs[4] = {num(s0, "c_s"), num(s1, "c_s"), num(s2, "c_s"), num(s3, "c_s")};
    const double k[4] = {num(s0, "k"), num(s1, "k"), num(s2, "k"), num(s3, "k")};
    EXPECT_LE(cs[0], cs[1]);
    EXPECT_LE(cs[1], cs[2]);
    EXPECT_LE(cs[2], cs[3]);
    EXPECT_DOUBLE_EQ(num(s3, "path_length"), 30.0);
    EXPECT_DOUBLE_EQ(num(s2, "sim_time"), 4.0);
    // 0-5 m, 5-10 m, then half of the 10-30 m step (cut at 20 m).
    const double cs20 = 0.5 * (cs[2] + cs[3]);
    const double k20 = 0.5 * (k[2] + k[3]);
    EXPECT_NEAR(a.cov_rate,
                (2.5 * (cs[0] + cs[1]) + 2.5 * (cs[1] + cs[2]) + 5.0 * (cs[2] + cs20)) / 20.0,
                1e-6);
    EXPECT_NEAR(a.ep_auc,
                1.0 - (2.5 * (k[0] + k[1]) + 2.5 * (k[1] + k[2]) + 5.0 * (k[2] + k20)) / 20.0,
                1e-6);
    ASSERT_EQ(a.c_s_at.size(), 3u);
    EXPECT_NEAR(a.c_s_at[0], cs[1], 1e-6);   // 5 m
    EXPECT_NEAR(a.c_s_at[1], cs[2], 1e-6);   // 10 m
    EXPECT_NEAR(a.c_s_at[2], cs20, 1e-6);    // 20 m
    // ---- semantics: walls and floor only, both scored ----
    EXPECT_GT(a.metrics_observed.miou_excl, 0.9);
    EXPECT_GT(a.metrics_observed.acc, 0.95);
    EXPECT_LT(a.metrics_all.acc, a.metrics_observed.acc);  // unobserved = wrong
    EXPECT_EQ(a.metrics_all.n_points, a.eval_counts.queries);
    EXPECT_EQ(a.metrics_all.n_observed + a.metrics_all.n_unobserved, a.eval_counts.queries);
    EXPECT_GT(a.eval_counts.not_scored_class, 0);  // the ceiling (21) is not scored
    EXPECT_LE(a.primitives_total, a.primitives_built_total);
    EXPECT_GT(a.primitives_total, 0);

    // ---- determinism: same seed, same bytes; another seed, another noise ----
    EXPECT_EQ(lines_a, lines_b);
    EXPECT_EQ(resultJson(a), resultJson(b));
    EXPECT_NE(lines_a, lines_c);
    EXPECT_TRUE(aligned_b && aligned_c);
    EXPECT_EQ(entropy_b, b.observed_cells);
    EXPECT_EQ(entropy_c, c.observed_cells);
    // The JSON parses and names the primary numbers.
    JsonValue doc;
    std::string error;
    ASSERT_TRUE(parseJson(resultJson(a), doc, &error)) << error;
    EXPECT_NEAR(doc.find("cov_rate")->number, a.cov_rate, 1e-6);
    EXPECT_NEAR(doc.find("ep_auc")->number, a.ep_auc, 1e-6);
    EXPECT_NEAR(doc.find("miou")->number, a.metrics_all.miou_excl, 1e-6);
    ASSERT_TRUE(parseJson(timingJson(a), doc, &error)) << error;
    ASSERT_TRUE(parseJson(protocolJson(config, settings, bounds, config.camera), doc, &error))
        << error;
    Provenance provenance;
    provenance.overrides = config.mapper_overrides;
    ASSERT_TRUE(parseJson(provenanceJson(provenance), doc, &error)) << error;
    ASSERT_TRUE(parseJson(loadAverageJson(), doc, &error)) << error;
    EXPECT_GE(ompThreadLimit(), 1);
}

TEST(HelixSimEpisode, MapCsvMatchesTheCellViews) {
    const MapperSettings settings = protocolMapperSettings();
    const MapBounds bounds = startCentredBounds(Eigen::Vector3d::Zero(), 4.0, -1.0, 3.0, 0.05);
    MapperAdapter adapter(settings, bounds);
    // A 1 m x 1 m floor patch seen from above.
    MapperFrame frame;
    frame.origin = {{0.5f, 0.5f, 1.5f}};
    for (int i = 0; i < 40; ++i) {
        for (int j = 0; j < 40; ++j) {
            frame.xyz.insert(frame.xyz.end(), {0.0125f + 0.025f * i, 0.0125f + 0.025f * j, 0.02f});
            for (int c = 0; c < kNumSun37; ++c) {
                frame.alpha.push_back(c == 1 ? 334.0f : 1.0f);
            }
            frame.gt.push_back(1);
            frame.rgb.insert(frame.rgb.end(), 3, static_cast<uint8_t>(0));
        }
    }
    const InsertStats stats = adapter.insert(frame);
    EXPECT_EQ(stats.points, 1600);
    EXPECT_GT(stats.primitives, 0);
    EXPECT_LE(stats.primitives, stats.primitives_built);
    EXPECT_EQ(adapter.numFrames(), 1);
    // An empty frame is a no-op.
    MapperFrame empty;
    EXPECT_EQ(adapter.insert(empty).points, 0);
    const std::size_t cells = adapter.numCells();
    ASSERT_GT(cells, 100u);

    MapSnapshot snap(0.05);
    adapter.snapshot(snap);
    EXPECT_EQ(snap.num_cells, cells);
    EXPECT_EQ(snap.entropy.size(), cells);
    // The cell under the patch centre: floor, traversable, vacuity 0.1.
    const hesfm::HelixCell* cell = snap.view.at(Eigen::Vector3d(0.52, 0.52, 0.02));
    ASSERT_NE(cell, nullptr);
    EXPECT_EQ(cell->pred_class, 1);
    EXPECT_NEAR(cell->vacuity, 0.1f, 1e-5f);
    EXPECT_GE(cell->nav_cost, 0);
    EXPECT_LE(cell->nav_cost, 50);
    // Entropy of that cell, recomputed from the map's class posterior.
    {
        const auto map_cell = adapter.map().getCell(Eigen::Vector3d(0.52, 0.52, 0.02));
        ASSERT_TRUE(static_cast<bool>(map_cell));
        const hesfm::VectorXd p = map_cell->state.getProbabilities();
        ASSERT_EQ(p.size(), kNumSun37);
        double h = 0.0;
        for (int c = 0; c < p.size(); ++c) {
            if (p(c) > 0.0) {
                h -= p(c) * std::log(p(c));
            }
        }
        h /= std::log(static_cast<double>(kNumSun37));
        EXPECT_NEAR(snap.entropyAt(Eigen::Vector3d(0.52, 0.52, 0.02)), h, 1e-5);
        EXPECT_GT(h, 0.0);
        EXPECT_LT(h, 1.0);
        EXPECT_NEAR(cell->confidence, p.maxCoeff(), 1e-6);
    }
    // Both map accessors agree at that cell.
    CellSample via_map, via_view;
    ASSERT_TRUE(semanticMapQuery(adapter.map())(Eigen::Vector3d(0.525, 0.525, 0.025), via_map));
    ASSERT_TRUE(snapshotQuery(snap)(Eigen::Vector3d(0.525, 0.525, 0.025), via_view));
    EXPECT_EQ(via_map.pred_class, via_view.pred_class);
    EXPECT_NEAR(via_map.vacuity, via_view.vacuity, 1e-6);
    EXPECT_NEAR(via_map.confidence, via_view.confidence, 1e-6);
    EXPECT_FALSE(semanticMapQuery(adapter.map())(Eigen::Vector3d(3.0, 3.0, 2.0), via_map));
    EXPECT_FALSE(snapshotQuery(snap)(Eigen::Vector3d(3.0, 3.0, 2.0), via_view));

    TempDir tmp;
    std::string error;
    ASSERT_TRUE(writeMapCsv(adapter.map(), tmp.path + "/map.csv", &error)) << error;
    std::ifstream in(tmp.path + "/map.csv");
    std::string line;
    ASSERT_TRUE(static_cast<bool>(std::getline(in, line)));
    EXPECT_EQ(line, "x,y,z,label,conf,vacuity,conflict,f_trav,f_obs,nav_cost");
    std::size_t rows = 0;
    std::string previous;
    while (std::getline(in, line)) {
        EXPECT_LE(previous, line);  // sorted
        previous = line;
        ++rows;
    }
    EXPECT_EQ(rows, cells);
}

TEST(HelixSimEpisode, MapDumpStepPathNamesTheFrame) {
    EXPECT_EQ(mapDumpStepPath("out/map.csv", 7), "out/map_step007.csv");
    EXPECT_EQ(mapDumpStepPath("out/map", 12), "out/map_step012.csv");
    EXPECT_EQ(mapDumpStepPath("map.csv", 1234), "map_step1234.csv");
    EXPECT_EQ(mapDumpStepPath("a.csv.csv", 0), "a.csv_step000.csv");
}

namespace {

std::string fileText(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

/// The rows of a map CSV, each split into its numbers; `header` gets line 1.
std::vector<std::vector<double>> mapCsvRows(const std::string& path, std::string& header) {
    std::vector<std::vector<double>> rows;
    std::ifstream in(path);
    std::getline(in, header);
    std::string line;
    while (std::getline(in, line)) {
        std::vector<double> row;
        std::stringstream fields(line);
        std::string field;
        while (std::getline(fields, field, ',')) {
            row.push_back(std::strtod(field.c_str(), nullptr));
        }
        rows.push_back(row);
    }
    return rows;
}

}  // namespace

TEST(HelixSimEpisode, MapDumpObserverWritesSnapshotsAndChangesNoResult) {
    // The box room of BoxRoomEndToEnd, three frames along a short line.
    const Scene room = makeRoom(Eigen::Vector3f(-1.98f, -1.48f, 0.02f), Eigen::Vector3f(2.02f, 1.52f, 2.52f));
    Bvh bvh;
    bvh.build(room.vertices, room.faces);
    std::vector<SurfaceSample> samples;
    sampleSurface(room, 0.01, 11, samples);
    VoxelSet voxels;
    buildGtVoxels(samples, 0.05, 0.9, voxels);
    for (auto& v : voxels.voxels) {
        v.flags |= kVoxelObservable;
    }
    SimConfig config = defaultSimConfig();
    config.camera.width = 106;
    config.camera.height = 60;
    const MapperSettings settings = protocolMapperSettings();
    const Renderer renderer(room, bvh, config.camera);
    const MapBounds bounds = startCentredBounds(Eigen::Vector3d(0.0, 0.0, 1.2), config.bounds_margin_xy,
                                                config.bounds_z_min, config.bounds_z_max, 0.05);
    TempDir tmp;
    const std::string dump_path = tmp.path + "/map.csv";

    // The same episode without and with a snapshot every second frame.
    auto run = [&](bool dump, std::vector<std::string>& lines, std::string& result,
                   const std::string& final_csv) {
        OracleModel model(0.1);
        Episode episode(config, settings, room, voxels, model, bounds, 5);
        MapDumpObserver dumper(episode.mapper(), dump_path, 2);
        if (dump) {
            episode.addObserver(&dumper);
        }
        for (int i = 0; i < 3; ++i) {
            const StepRecord& rec = episode.observe(
                renderer, makeBodyPose(0.3 * i, 0.2 * i, 1.2, i * kPi / 2.0), 0.3 * i, 2.0 * i, i, 0);
            lines.push_back(withoutVolatile(stepJson(rec)));
        }
        result = resultJson(episode.finish());
        std::string error;
        ASSERT_TRUE(writeMapCsv(episode.mapper().map(), final_csv, &error)) << error;
        EXPECT_EQ(dumper.written(), dump ? 2 : 0);  // frames 0 and 2
        EXPECT_EQ(dumper.failed(), 0);
        if (!dump) {
            return;
        }
        // Every row is one cell view, in the hesfm_benchmark column order.
        std::string header;
        const std::vector<std::vector<double>> rows = mapCsvRows(final_csv, header);
        EXPECT_EQ(header, "x,y,z,label,conf,vacuity,conflict,f_trav,f_obs,nav_cost");
        const auto views = episode.mapper().map().getCellViews();
        ASSERT_EQ(rows.size(), views.size());
        auto key = [](double x, double y, double z) {
            // Cell centres sit at odd multiples of 0.025 m.
            return std::make_tuple(std::lround(x * 40.0), std::lround(y * 40.0),
                                   std::lround(z * 40.0));
        };
        std::map<std::tuple<long, long, long>, const hesfm::SemanticMap::CellView*> by_key;
        for (const auto& v : views) {
            by_key[key(v.x, v.y, v.z)] = &v;
        }
        ASSERT_EQ(by_key.size(), views.size());
        std::set<int> labels;
        for (const std::vector<double>& row : rows) {
            ASSERT_EQ(row.size(), 10u);
            const auto it = by_key.find(key(row[0], row[1], row[2]));
            ASSERT_NE(it, by_key.end());
            const hesfm::SemanticMap::CellView& v = *it->second;
            EXPECT_NEAR(row[0], v.x, 1e-4);
            EXPECT_NEAR(row[1], v.y, 1e-4);
            EXPECT_NEAR(row[2], v.z, 1e-4);
            EXPECT_EQ(static_cast<int>(row[3]), static_cast<int>(v.pred_class));
            EXPECT_NEAR(row[4], v.confidence, 1e-5);
            EXPECT_NEAR(row[5], v.vacuity, 1e-5);
            EXPECT_NEAR(row[6], v.conflict, 1e-5);
            EXPECT_NEAR(row[7], v.trav, 1e-5);
            EXPECT_NEAR(row[8], v.obs, 1e-5);
            EXPECT_EQ(static_cast<int>(row[9]), static_cast<int>(v.nav_cost));
            labels.insert(static_cast<int>(row[3]));
        }
        EXPECT_GE(labels.size(), 2u);  // floor and wall at least
        // A write that fails is counted, the first error kept, no exception.
        MapDumpObserver bad(episode.mapper(), tmp.path + "/no/such/dir/map.csv", 2);
        FrameObservation observation;
        observation.frame = 1;
        bad.onFrame(observation);  // not a multiple of 2: nothing to write
        EXPECT_EQ(bad.failed(), 0);
        observation.frame = 2;
        bad.onFrame(observation);
        EXPECT_EQ(bad.written(), 0);
        EXPECT_EQ(bad.failed(), 1);
        EXPECT_NE(bad.error().find("cannot write"), std::string::npos);
    };

    std::vector<std::string> lines_plain, lines_dump;
    std::string result_plain, result_dump;
    run(false, lines_plain, result_plain, tmp.path + "/final_plain.csv");
    run(true, lines_dump, result_dump, tmp.path + "/final_dump.csv");

    // No result changes: same step lines and result, same final map.
    EXPECT_EQ(lines_plain, lines_dump);
    EXPECT_EQ(result_plain, result_dump);
    const std::string final_plain = fileText(tmp.path + "/final_plain.csv");
    EXPECT_FALSE(final_plain.empty());
    EXPECT_EQ(final_plain, fileText(tmp.path + "/final_dump.csv"));
    // Snapshots after frames 0 and 2 only; the last one is the final map.
    namespace fs = std::filesystem;
    EXPECT_TRUE(fs::exists(tmp.path + "/map_step000.csv"));
    EXPECT_FALSE(fs::exists(tmp.path + "/map_step001.csv"));
    EXPECT_EQ(fileText(tmp.path + "/map_step002.csv"), final_plain);
    std::string header;
    EXPECT_LT(mapCsvRows(tmp.path + "/map_step000.csv", header).size(),
              mapCsvRows(tmp.path + "/map_step002.csv", header).size());  // the map grows
}

// =============================================================================
// Policies, executor and the episode loop
// =============================================================================

namespace {

/// All-navigable grid with 0.05 m cells covering [x0, x0 + nx r) x [y0, y0 + ny r).
NavGrid makeFineGrid(int ix0, int iy0, int nx, int ny) {
    NavGrid grid;
    grid.resolution = 0.05;
    grid.ix0 = ix0;
    grid.iy0 = iy0;
    grid.resize(nx, ny);
    std::fill(grid.navigable.begin(), grid.navigable.end(), static_cast<uint8_t>(1));
    return grid;
}

Goal makeGoal(double x, double y, double yaw, const std::string& type = "test", double score = 0.0) {
    Goal g;
    g.x = x;
    g.y = y;
    g.z = 1.2;
    g.yaw = yaw;
    g.type = type;
    g.score = score;
    return g;
}

RobotPose makeRobot(double x, double y, double yaw) {
    RobotPose p;
    p.x = x;
    p.y = y;
    p.z = 1.2;
    p.yaw = yaw;
    return p;
}

/// Returns the same list on every step and records what it was given.
class ScriptedPolicy : public Policy {
public:
    std::vector<std::vector<Goal>> script;  ///< goals of step 1, 2, ... (the last one repeats)
    std::vector<PolicyInput> inputs;
    std::vector<std::size_t> map_cells;
    std::vector<CycleFeedback> feedback;

    std::vector<Goal> plan(const PolicyInput& input) override {
        inputs.push_back(input);
        map_cells.push_back(input.map != nullptr ? input.map->size() : 0);
        if (script.empty()) {
            return {};
        }
        const std::size_t i = std::min(inputs.size() - 1, script.size() - 1);
        return script[i];
    }
    std::string name() const override { return "scripted"; }
    void onCycle(const CycleFeedback& f) override { feedback.push_back(f); }
};

class CountingObserver : public FrameObserver {
public:
    std::vector<int> frames;
    std::vector<int> plan_steps;
    std::vector<int> frames_in_step;
    std::vector<std::size_t> points;
    std::vector<double> path;
    bool estimate_is_truth = true;
    void onFrame(const FrameObservation& o) override {
        frames.push_back(o.frame);
        plan_steps.push_back(o.plan_step);
        frames_in_step.push_back(o.frame_in_step);
        points.push_back(o.points.size());
        path.push_back(o.path_length);
        estimate_is_truth = estimate_is_truth && o.estimated_body_pose.isApprox(o.body_pose);
    }
};

/// The closed test room with everything an episode needs.
struct ExecutorFixture {
    Scene room;
    Bvh bvh;
    VoxelSet voxels;
    SimConfig config;
    MapperSettings settings;
    MapBounds bounds;
    NavGrid grid;

    ExecutorFixture() {
        room = makeRoom(Eigen::Vector3f(-1.98f, -1.48f, 0.02f), Eigen::Vector3f(2.02f, 1.52f, 2.52f));
        bvh.build(room.vertices, room.faces);
        std::vector<SurfaceSample> samples;
        sampleSurface(room, 0.02, 11, samples);
        buildGtVoxels(samples, 0.05, 0.9, voxels);
        for (auto& v : voxels.voxels) {
            v.flags |= kVoxelObservable;
        }
        config = defaultSimConfig();
        config.camera.width = 53;   // an eighth of the protocol camera: fast
        config.camera.height = 30;
        settings = protocolMapperSettings();
        bounds = startCentredBounds(Eigen::Vector3d(0.0, 0.0, 1.2), config.bounds_margin_xy,
                                    config.bounds_z_min, config.bounds_z_max, 0.05);
        grid = makeFineGrid(-30, -20, 60, 40);  // x in [-1.5, 1.5), y in [-1, 1)
    }
};

struct ExecutorRun {
    ExecutorStats stats;
    EpisodeResult result;
    std::vector<std::string> cycles;  ///< cycle lines without "volatile"
    std::vector<std::string> steps;   ///< frame lines without "volatile"
    std::vector<StepRecord> frames;
};

ExecutorRun runExecutor(const ExecutorFixture& fx, const ExecutorConfig& exec, Policy& policy,
                        const RobotPose& start, uint64_t noise_seed, uint64_t policy_seed,
                        FrameObserver* observer = nullptr, void* extra = nullptr,
                        SimLayers* layers = nullptr) {
    ExecutorRun out;
    OracleModel model(0.1);
    const Renderer renderer(fx.room, fx.bvh, fx.config.camera);
    Episode episode(fx.config, fx.settings, fx.room, fx.voxels, model, fx.bounds, noise_seed);
    episode.addObserver(layers);
    episode.addObserver(observer);
    Executor executor(exec, fx.grid, episode, renderer, policy, SimRng(policy_seed));
    executor.setExtra(extra);
    if (layers != nullptr) {
        executor.setPoseEstimator(layers);
        executor.setPlanningLayers(layers);
    }
    out.stats = executor.run(start);
    out.result = episode.finish();
    for (const CycleRecord& c : executor.cycles()) {
        out.cycles.push_back(withoutVolatile(cycleJson(c)));
    }
    out.frames = episode.steps();
    for (const StepRecord& s : out.frames) {
        out.steps.push_back(withoutVolatile(stepJson(s)));
    }
    return out;
}

}  // namespace

TEST(HelixSimPolicy, RngIsSeededAndStreamsDiffer) {
    SimRng a(7), b(7), c(8);
    std::vector<double> va, vb, vc;
    for (int i = 0; i < 1000; ++i) {
        va.push_back(a.uniform());
        vb.push_back(b.uniform());
        vc.push_back(c.uniform());
        EXPECT_GT(va.back(), 0.0);
        EXPECT_LT(va.back(), 1.0);
    }
    EXPECT_EQ(va, vb);
    EXPECT_NE(va, vc);
    double mean = 0.0;
    for (double v : va) {
        mean += v / va.size();
    }
    EXPECT_NEAR(mean, 0.5, 0.05);

    SimRng base(3);
    SimRng f0 = base.fork(0), f1 = base.fork(1), f0_again = base.fork(0);
    EXPECT_EQ(base.state(), 3u);  // fork does not advance
    const uint64_t x0 = f0.next();
    EXPECT_EQ(x0, f0_again.next());
    EXPECT_NE(x0, f1.next());

    SimRng ints(5);
    std::set<int> seen;
    for (int i = 0; i < 500; ++i) {
        const int v = ints.uniformInt(4);
        ASSERT_GE(v, 0);
        ASSERT_LT(v, 4);
        seen.insert(v);
    }
    EXPECT_EQ(seen.size(), 4u);
    EXPECT_EQ(ints.uniformInt(0), 0);

    // The episode seed depends on every part of the episode's identity.
    const uint64_t s = episodeSeed("scene0019_00", 0, 1, "policy");
    EXPECT_EQ(s, episodeSeed("scene0019_00", 0, 1, "policy"));
    EXPECT_NE(s, episodeSeed("scene0019_01", 0, 1, "policy"));
    EXPECT_NE(s, episodeSeed("scene0019_00", 1, 1, "policy"));
    EXPECT_NE(s, episodeSeed("scene0019_00", 0, 2, "policy"));
    EXPECT_NE(s, episodeSeed("scene0019_00", 0, 1, "drift"));
}

TEST(HelixSimPolicy, RandomGoalsAreUniformInTheDisc) {
    RandomPolicyConfig cfg;
    cfg.candidates = 4000;
    RandomPolicy policy(cfg);
    EXPECT_EQ(policy.name(), "random");
    SimRng rng(11);
    PolicyInput input;
    input.pose = makeRobot(1.0, -2.0, 0.3);
    input.rng = &rng;
    const std::vector<Goal> goals = policy.plan(input);
    ASSERT_EQ(goals.size(), 4000u);
    int inner = 0;
    int quadrant[4] = {0, 0, 0, 0};
    double yaw_min = 10.0, yaw_max = -10.0;
    for (const Goal& g : goals) {
        const double dx = g.x - 1.0, dy = g.y + 2.0;
        const double r = std::hypot(dx, dy);
        ASSERT_LE(r, 3.0);
        inner += r < 3.0 / std::sqrt(2.0) ? 1 : 0;  // half of the area
        ++quadrant[(dx >= 0 ? 1 : 0) + (dy >= 0 ? 2 : 0)];
        EXPECT_EQ(g.type, "random");
        EXPECT_DOUBLE_EQ(g.z, 1.2);
        yaw_min = std::min(yaw_min, g.yaw);
        yaw_max = std::max(yaw_max, g.yaw);
    }
    EXPECT_NEAR(inner, 2000, 150);
    for (int q : quadrant) {
        EXPECT_NEAR(q, 1000, 120);
    }
    EXPECT_GE(yaw_min, -kPi);
    EXPECT_LE(yaw_max, kPi);
    EXPECT_LT(yaw_min, -3.0);
    EXPECT_GT(yaw_max, 3.0);

    // Same stream, same goals.
    SimRng again(11);
    input.rng = &again;
    const std::vector<Goal> repeat = policy.plan(input);
    ASSERT_EQ(repeat.size(), goals.size());
    EXPECT_DOUBLE_EQ(repeat[17].x, goals[17].x);
    EXPECT_DOUBLE_EQ(repeat[3999].yaw, goals[3999].yaw);
    // No stream, no goal.
    input.rng = nullptr;
    EXPECT_TRUE(policy.plan(input).empty());
}

TEST(HelixSimPolicy, RegistryBuildsRejectsAndExtends) {
    const std::vector<std::string> names = policyNames();
    EXPECT_TRUE(std::find(names.begin(), names.end(), "random") != names.end());
    EXPECT_TRUE(std::is_sorted(names.begin(), names.end()));

    PolicyOptions options;
    std::string error;
    std::unique_ptr<Policy> p = makePolicy("random", options, &error);
    ASSERT_TRUE(p != nullptr) << error;
    EXPECT_EQ(p->name(), "random");
    JsonValue doc;
    ASSERT_TRUE(parseJson(p->describeJson(), doc, &error)) << error;
    EXPECT_DOUBLE_EQ(doc.find("radius")->number, 3.0);
    EXPECT_DOUBLE_EQ(doc.find("candidates")->number, 64.0);

    options.params["radius"] = "1.5";
    options.params["candidates"] = "8";
    p = makePolicy("random", options, &error);
    ASSERT_TRUE(p != nullptr) << error;
    EXPECT_DOUBLE_EQ(static_cast<RandomPolicy*>(p.get())->config().radius, 1.5);
    EXPECT_EQ(static_cast<RandomPolicy*>(p.get())->config().candidates, 8);

    options.params["raduis"] = "2";  // a typo must not pass
    EXPECT_TRUE(makePolicy("random", options, &error) == nullptr);
    EXPECT_NE(error.find("raduis"), std::string::npos);
    options.params.clear();
    options.params["radius"] = "-1";
    EXPECT_TRUE(makePolicy("random", options, &error) == nullptr);

    options.params.clear();
    EXPECT_TRUE(makePolicy("no_such_policy", options, &error) == nullptr);
    EXPECT_NE(error.find("no_such_policy"), std::string::npos);
    EXPECT_NE(error.find("random"), std::string::npos);

    // A planner is added by registering a factory.
    registerPolicy("scripted_test", [](const PolicyOptions&) {
        return std::unique_ptr<Policy>(new ScriptedPolicy());
    });
    p = makePolicy("scripted_test", options, &error);
    ASSERT_TRUE(p != nullptr) << error;
    EXPECT_EQ(p->name(), "scripted");
}

TEST(HelixSimExecutor, WrapAngleAndClock) {
    EXPECT_NEAR(wrapAngle(0.0), 0.0, 1e-15);
    EXPECT_NEAR(wrapAngle(kPi), kPi, 1e-12);
    EXPECT_NEAR(wrapAngle(-kPi), kPi, 1e-12);       // (-pi, pi]
    EXPECT_NEAR(wrapAngle(3.0 * kPi / 2.0), -kPi / 2.0, 1e-12);
    EXPECT_NEAR(wrapAngle(-7.0 * kPi + 0.25), -kPi + 0.25, 1e-9);
    EXPECT_NEAR(wrapAngle(100.0 * kPi + 0.5), 0.5, 1e-9);

    const ExecutorConfig cfg;
    // The protocol constants.
    EXPECT_DOUBLE_EQ(cfg.snap_radius, 0.2);
    EXPECT_DOUBLE_EQ(cfg.min_move, 0.3);
    EXPECT_DOUBLE_EQ(cfg.min_turn_deg, 20.0);
    EXPECT_DOUBLE_EQ(cfg.fallback_turn_deg, 90.0);
    EXPECT_EQ(cfg.max_fallbacks, 3);
    EXPECT_DOUBLE_EQ(cfg.frame_spacing, 0.5);
    EXPECT_DOUBLE_EQ(cfg.speed, 0.5);
    EXPECT_DOUBLE_EQ(cfg.yaw_rate, 0.6);
    EXPECT_DOUBLE_EQ(cfg.plan_time, 2.0);
    EXPECT_DOUBLE_EQ(cfg.budget_path, 20.0);
    EXPECT_EQ(cfg.budget_steps, 30);
    EXPECT_DOUBLE_EQ(cfg.wall_clock_cap_s, 1800.0);  // a safety net (it was 600 s)
    EXPECT_DOUBLE_EQ(cfg.z_flight, 1.2);
    // The struct keeps the start and stop rules as they were; the protocol
    // values come from the simulator configuration.
    EXPECT_EQ(cfg.start_panorama_frames, 1);
    EXPECT_FALSE(cfg.no_goal_stop);
    const ExecutorConfig protocol = executorConfigFrom(defaultSimConfig());
    EXPECT_EQ(protocol.start_panorama_frames, 4);
    EXPECT_TRUE(protocol.no_goal_stop);
    EXPECT_EQ(protocol.budget_steps, 200);
    // 2 s + path / 0.5 m/s + turn / 0.6 rad/s.
    EXPECT_DOUBLE_EQ(stepDuration(0.0, 0.0, cfg), 2.0);
    EXPECT_DOUBLE_EQ(stepDuration(3.0, 0.0, cfg), 8.0);
    EXPECT_DOUBLE_EQ(stepDuration(0.0, 1.2, cfg), 4.0);
    EXPECT_DOUBLE_EQ(stepDuration(1.5, 0.6, cfg), 6.0);

    SimConfig sim = defaultSimConfig();
    sim.budget_path_m = 7.0;
    sim.budget_steps = 9;
    sim.frame_spacing_m = 0.25;
    sim.z_flight = 1.5;
    sim.start_panorama_frames = 6;
    sim.no_goal_stop = false;
    const ExecutorConfig from = executorConfigFrom(sim);
    EXPECT_DOUBLE_EQ(from.budget_path, 7.0);
    EXPECT_EQ(from.budget_steps, 9);
    EXPECT_DOUBLE_EQ(from.frame_spacing, 0.25);
    EXPECT_DOUBLE_EQ(from.z_flight, 1.5);
    EXPECT_EQ(from.start_panorama_frames, 6);
    EXPECT_FALSE(from.no_goal_stop);
    JsonValue doc;
    std::string error;
    ASSERT_TRUE(parseJson(executorConfigJson(from), doc, &error)) << error;
    EXPECT_DOUBLE_EQ(doc.find("budget_steps")->number, 9.0);
    EXPECT_DOUBLE_EQ(doc.find("start_panorama_frames")->number, 6.0);
    EXPECT_FALSE(doc.find("no_goal_stop")->boolean);
}

TEST(HelixSimExecutor, GoalFilterTakesTheFirstQualifyingGoal) {
    // 4 m x 4 m, a wall two cells thick at x in [2.0, 2.1) cuts it in two.
    NavGrid grid = makeFineGrid(0, 0, 80, 80);
    for (int j = 0; j < 80; ++j) {
        grid.navigable[grid.index(40, j)] = 0;
        grid.navigable[grid.index(41, j)] = 0;
    }
    const ExecutorConfig cfg;
    const RobotPose robot = makeRobot(1.0, 1.0, 0.0);
    const double nan = std::numeric_limits<double>::quiet_NaN();

    std::vector<Goal> goals;
    goals.push_back(makeGoal(nan, 1.0, 0.0, "a"));           // invalid
    goals.push_back(makeGoal(-1.0, 1.0, 0.0, "b"));          // 1 m outside the mask
    goals.push_back(makeGoal(3.0, 1.0, 0.0, "c"));           // behind the wall
    goals.push_back(makeGoal(1.1, 1.0, 10.0 * kDeg, "d"));   // 0.1 m and 10 deg: a stall
    goals.push_back(makeGoal(2.04, 1.512, 1.0, "e", 0.7));   // in the wall, 0.066 m from free
    goals.push_back(makeGoal(1.5, 1.5, 0.0, "f"));           // fine, but ranked lower

    const GoalSelection sel = selectGoal(grid, robot, goals, cfg);
    ASSERT_EQ(sel.index, 4);
    ASSERT_EQ(sel.rejected.size(), 4u);
    EXPECT_EQ(sel.rejected[0], RejectReason::INVALID);
    EXPECT_EQ(sel.rejected[1], RejectReason::NOT_NAVIGABLE);
    EXPECT_EQ(sel.rejected[2], RejectReason::UNREACHABLE);
    EXPECT_EQ(sel.rejected[3], RejectReason::STALL);
    EXPECT_EQ(sel.rejected_by_reason[0], 1);
    EXPECT_EQ(sel.rejected_by_reason[1], 1);
    EXPECT_EQ(sel.rejected_by_reason[2], 1);
    EXPECT_EQ(sel.rejected_by_reason[3], 1);
    EXPECT_TRUE(sel.snapped);
    EXPECT_NEAR(sel.goal.x, 1.975, 1e-9);   // centre of the free cell left of the wall
    EXPECT_NEAR(sel.goal.y, 1.525, 1e-9);
    EXPECT_NEAR(sel.snap_distance, std::hypot(0.065, 0.013), 1e-9);
    EXPECT_LE(sel.snap_distance, cfg.snap_radius);
    EXPECT_DOUBLE_EQ(sel.goal.z, cfg.z_flight);
    EXPECT_DOUBLE_EQ(sel.goal.yaw, 1.0);
    EXPECT_DOUBLE_EQ(sel.dyaw, 1.0);
    EXPECT_EQ(sel.goal.type, "e");
    EXPECT_DOUBLE_EQ(sel.goal.score, 0.7);
    ASSERT_TRUE(sel.path.found);
    EXPECT_NEAR(sel.path.length, std::hypot(0.975, 0.525), 1e-6);  // free line of sight
    EXPECT_NEAR(sel.path.waypoints.front().x(), 1.0, 1e-12);
    EXPECT_NEAR(sel.path.waypoints.back().x(), 1.975, 1e-9);
    EXPECT_STREQ(rejectReasonName(RejectReason::INVALID), "invalid");
    EXPECT_STREQ(rejectReasonName(RejectReason::NOT_NAVIGABLE), "not_navigable");
    EXPECT_STREQ(rejectReasonName(RejectReason::UNREACHABLE), "unreachable");
    EXPECT_STREQ(rejectReasonName(RejectReason::STALL), "stall");

    // ---- none qualifies: every goal is examined ----
    goals.resize(4);
    const GoalSelection none = selectGoal(grid, robot, goals, cfg);
    EXPECT_EQ(none.index, -1);
    EXPECT_EQ(none.rejected.size(), 4u);
    EXPECT_FALSE(none.path.found);
    const GoalSelection empty = selectGoal(grid, robot, {}, cfg);
    EXPECT_EQ(empty.index, -1);
    EXPECT_TRUE(empty.rejected.empty());

    // ---- the snap radius: 0.2 m ----
    // Outside the grid on the left; the nearest free centre is at x = 0.025.
    auto one = [&](const Goal& g) { return selectGoal(grid, robot, {g}, cfg); };
    const GoalSelection near_edge = one(makeGoal(-0.17, 1.025, 0.0));  // 0.195 m
    EXPECT_EQ(near_edge.index, 0);
    EXPECT_TRUE(near_edge.snapped);
    EXPECT_NEAR(near_edge.snap_distance, 0.195, 1e-9);
    const GoalSelection far_edge = one(makeGoal(-0.18, 1.025, 0.0));   // 0.205 m
    EXPECT_EQ(far_edge.index, -1);
    EXPECT_EQ(far_edge.rejected_by_reason[static_cast<int>(RejectReason::NOT_NAVIGABLE)], 1);
    // A goal in a free cell is not moved.
    const GoalSelection free_goal = one(makeGoal(1.513, 1.777, 0.0));
    EXPECT_EQ(free_goal.index, 0);
    EXPECT_FALSE(free_goal.snapped);
    EXPECT_DOUBLE_EQ(free_goal.snap_distance, 0.0);
    EXPECT_DOUBLE_EQ(free_goal.goal.x, 1.513);
    EXPECT_DOUBLE_EQ(free_goal.goal.y, 1.777);

    // ---- the stall test: move >= 0.3 m or turn >= 20 deg ----
    EXPECT_EQ(one(makeGoal(1.29, 1.0, 0.0)).index, -1);                 // 0.29 m, no turn
    EXPECT_EQ(one(makeGoal(1.30, 1.0, 0.0)).index, 0);                  // 0.30 m
    EXPECT_EQ(one(makeGoal(1.0, 1.0, 19.9 * kDeg)).index, -1);          // 19.9 deg in place
    EXPECT_EQ(one(makeGoal(1.0, 1.0, 20.0 * kDeg)).index, 0);           // 20 deg in place
    EXPECT_EQ(one(makeGoal(1.0, 1.0, -20.0 * kDeg)).index, 0);
    EXPECT_EQ(one(makeGoal(1.1, 1.0, 25.0 * kDeg)).index, 0);           // short move, real turn
    EXPECT_EQ(one(makeGoal(1.0, 1.0, 0.0)).rejected_by_reason[static_cast<int>(RejectReason::STALL)], 1);
    const GoalSelection turn = one(makeGoal(1.0, 1.0, 2.0 * kPi - 0.5));  // the short way round
    ASSERT_EQ(turn.index, 0);
    EXPECT_NEAR(turn.dyaw, -0.5, 1e-9);
    EXPECT_NEAR(turn.goal.yaw, -0.5, 1e-9);
    EXPECT_NEAR(turn.path.length, 0.0, 1e-12);
    // The turn is measured from the robot's yaw, across the +-pi seam.
    const RobotPose seam = makeRobot(1.0, 1.0, 170.0 * kDeg);
    EXPECT_EQ(selectGoal(grid, seam, {makeGoal(1.0, 1.0, -175.0 * kDeg)}, cfg).index, -1);  // 15 deg
    EXPECT_EQ(selectGoal(grid, seam, {makeGoal(1.0, 1.0, -165.0 * kDeg)}, cfg).index, 0);   // 25 deg

    // ---- reachability follows the mask ----
    grid.navigable[grid.index(40, 60)] = 1;  // a door through the wall
    grid.navigable[grid.index(41, 60)] = 1;
    const GoalSelection through = selectGoal(grid, robot, {makeGoal(3.0, 1.0, 0.0)}, cfg);
    ASSERT_EQ(through.index, 0);
    EXPECT_GT(through.path.length, 2.0 + 1e-3);  // longer than the straight line
    for (std::size_t k = 1; k < through.path.waypoints.size(); ++k) {
        EXPECT_TRUE(lineOfSight(grid, through.path.waypoints[k - 1], through.path.waypoints[k]));
    }
}

TEST(HelixSimExecutor, NotNavigableGoalsAreCountedByCause) {
    // 20 x 10 cells of 0.05 m. Columns 0-7 are navigable; 8-11 are over the
    // floor but within the clearance of geometry (column 10); 12-15 are over
    // the floor and clear but not in the mask; 16-19 are off the floor.
    NavGrid grid = makeFineGrid(0, 0, 20, 10);
    for (int j = 0; j < grid.ny; ++j) {
        for (int i = 0; i < grid.nx; ++i) {
            const int c = grid.index(i, j);
            grid.navigable[c] = i < 8 ? 1 : 0;
            grid.footprint[c] = i < 16 ? 1 : 0;
            grid.occupied[c] = i == 10 ? 1 : 0;
            grid.distance[c] = i < 12 ? static_cast<float>(std::abs(i - 10) * 0.05) : 0.5f;
        }
    }
    grid.distance[grid.index(3, 5)] = 0.5f;  // (navigable cells are never asked)
    auto x = [](int column) { return (column + 0.5) * 0.05; };
    EXPECT_EQ(notNavigableCause(grid, x(9), 0.2), NotNavigableCause::CLEARANCE);
    EXPECT_EQ(notNavigableCause(grid, x(10), 0.2), NotNavigableCause::CLEARANCE);
    EXPECT_EQ(notNavigableCause(grid, x(13), 0.2), NotNavigableCause::OTHER);
    EXPECT_EQ(notNavigableCause(grid, x(17), 0.2), NotNavigableCause::OUTSIDE_FOOTPRINT);
    EXPECT_EQ(notNavigableCause(grid, -1.0, 0.2), NotNavigableCause::OUTSIDE_FOOTPRINT);
    EXPECT_STREQ(notNavigableCauseName(NotNavigableCause::OUTSIDE_FOOTPRINT),
                 "outside_footprint");
    EXPECT_STREQ(notNavigableCauseName(NotNavigableCause::CLEARANCE), "clearance");
    EXPECT_STREQ(notNavigableCauseName(NotNavigableCause::OTHER), "other");

    // The goal filter counts the cause of every NOT_NAVIGABLE rejection.
    ExecutorConfig exec;
    exec.snap_radius = 0.0;
    const RobotPose robot = makeRobot(x(0), 0.2, 0.0);
    const std::vector<Goal> goals = {makeGoal(x(17), 0.2, 0.0), makeGoal(x(13), 0.2, 0.0),
                                     makeGoal(5.0, 5.0, 0.0),   makeGoal(x(9), 0.2, 0.0),
                                     makeGoal(x(7), 0.2, 0.0),  makeGoal(x(18), 0.2, 0.0)};
    const GoalSelection sel = selectGoal(grid, robot, goals, exec);
    EXPECT_EQ(sel.index, 4);  // the first navigable goal; the last one is never examined
    EXPECT_EQ(sel.rejected_by_reason[static_cast<int>(RejectReason::NOT_NAVIGABLE)], 4);
    EXPECT_EQ(sel.not_navigable_cause[0], 2);  // outside the footprint (one of them off the grid)
    EXPECT_EQ(sel.not_navigable_cause[1], 1);  // clearance
    EXPECT_EQ(sel.not_navigable_cause[2], 1);  // other
    CycleRecord record;
    record.not_navigable_cause = sel.not_navigable_cause;
    EXPECT_NE(cycleJson(record).find("\"not_navigable_cause\": {\"outside_footprint\": 2, "
                                     "\"clearance\": 1, \"other\": 1}"),
              std::string::npos);

    // A grid without the footprint masks cannot tell.
    NavGrid bare = grid;
    bare.footprint.clear();
    EXPECT_EQ(notNavigableCause(bare, x(17), 0.2), NotNavigableCause::OTHER);
}

TEST(HelixSimExecutor, MotionFramesEveryHalfMetreAndAtTheGoal) {
    const ExecutorConfig cfg;
    const RobotPose from = makeRobot(0.0, 0.0, 0.0);
    const std::vector<Eigen::Vector2d> straight = {Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(1.7, 0.0)};

    // ---- 1.7 m with a 90 deg turn ----
    const MotionPlan plan = planMotion(from, straight, kPi / 2.0, 100.0, cfg);
    ASSERT_EQ(plan.frames.size(), 4u);
    const double arcs[4] = {0.5, 1.0, 1.5, 1.7};
    for (int i = 0; i < 4; ++i) {
        EXPECT_NEAR(plan.frames[i].arc, arcs[i], 1e-12);
        EXPECT_NEAR(plan.frames[i].x, arcs[i], 1e-12);
        EXPECT_NEAR(plan.frames[i].y, 0.0, 1e-12);
        // Yaw is linear in the arc length ...
        EXPECT_NEAR(plan.frames[i].yaw, (arcs[i] / 1.7) * kPi / 2.0, 1e-12);
        // ... and so is the clock: 2 s + s / 0.5 + turn so far / 0.6.
        EXPECT_NEAR(plan.frames[i].time,
                    2.0 + arcs[i] / 0.5 + (arcs[i] / 1.7) * (kPi / 2.0) / 0.6, 1e-12);
    }
    EXPECT_DOUBLE_EQ(plan.frames.back().yaw, kPi / 2.0);  // exactly the goal yaw
    EXPECT_FALSE(plan.truncated);
    EXPECT_NEAR(plan.length, 1.7, 1e-12);
    EXPECT_NEAR(plan.turn, kPi / 2.0, 1e-12);
    EXPECT_NEAR(plan.duration, 2.0 + 1.7 / 0.5 + (kPi / 2.0) / 0.6, 1e-12);
    EXPECT_NEAR(plan.duration, plan.frames.back().time, 1e-12);
    EXPECT_NEAR(plan.duration, stepDuration(plan.length, plan.turn, cfg), 1e-12);

    // ---- a multiple of the spacing: no double frame at the goal ----
    const MotionPlan one = planMotion(from, {Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(0.0, 1.0)}, 0.0, 100.0, cfg);
    ASSERT_EQ(one.frames.size(), 2u);
    EXPECT_NEAR(one.frames[0].y, 0.5, 1e-12);
    EXPECT_NEAR(one.frames[1].y, 1.0, 1e-12);
    EXPECT_NEAR(one.duration, 4.0, 1e-12);
    // ---- shorter than the spacing: the goal frame only ----
    const MotionPlan tiny = planMotion(from, {Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(0.4, 0.0)}, 0.0, 100.0, cfg);
    ASSERT_EQ(tiny.frames.size(), 1u);
    EXPECT_NEAR(tiny.frames[0].x, 0.4, 1e-12);

    // ---- a corner: frames follow the polyline ----
    const std::vector<Eigen::Vector2d> corner = {Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(1.0, 0.0),
                                                 Eigen::Vector2d(1.0, 0.8)};
    const MotionPlan bent = planMotion(from, corner, -kPi / 2.0, 100.0, cfg);
    ASSERT_EQ(bent.frames.size(), 4u);  // 0.5, 1.0, 1.5, 1.8
    EXPECT_NEAR(bent.frames[1].x, 1.0, 1e-12);
    EXPECT_NEAR(bent.frames[1].y, 0.0, 1e-12);
    EXPECT_NEAR(bent.frames[2].x, 1.0, 1e-12);
    EXPECT_NEAR(bent.frames[2].y, 0.5, 1e-12);
    EXPECT_NEAR(bent.frames[2].yaw, -(1.5 / 1.8) * kPi / 2.0, 1e-12);
    EXPECT_NEAR(bent.frames[3].y, 0.8, 1e-12);
    EXPECT_NEAR(bent.length, 1.8, 1e-12);

    // ---- the path budget cuts the move ----
    const MotionPlan cut = planMotion(from, straight, kPi / 2.0, 1.2, cfg);
    ASSERT_EQ(cut.frames.size(), 3u);  // 0.5, 1.0, 1.2
    EXPECT_TRUE(cut.truncated);
    EXPECT_NEAR(cut.length, 1.2, 1e-12);
    EXPECT_NEAR(cut.frames.back().x, 1.2, 1e-12);
    EXPECT_NEAR(cut.frames.back().yaw, (1.2 / 1.7) * kPi / 2.0, 1e-12);  // not the goal yaw
    EXPECT_NEAR(cut.turn, (1.2 / 1.7) * kPi / 2.0, 1e-12);
    EXPECT_NEAR(cut.duration, 2.0 + 1.2 / 0.5 + cut.turn / 0.6, 1e-12);
    // A budget that ends exactly at the goal is not a cut.
    EXPECT_FALSE(planMotion(from, straight, 0.0, 1.7, cfg).truncated);

    // ---- the yaw turns the short way, across the seam ----
    const RobotPose near_seam = makeRobot(0.0, 0.0, 170.0 * kDeg);
    const MotionPlan seam = planMotion(near_seam, {Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(1.0, 0.0)},
                                       -170.0 * kDeg, 100.0, cfg);
    ASSERT_EQ(seam.frames.size(), 2u);
    EXPECT_NEAR(std::fabs(seam.frames[0].yaw), kPi, 1e-9);  // half way: 180 deg
    EXPECT_NEAR(seam.turn, 20.0 * kDeg, 1e-12);
    EXPECT_NEAR(seam.frames[1].yaw, -170.0 * kDeg, 1e-12);

    // ---- a turn in place ----
    const MotionPlan spin = planMotion(from, {Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(0.0, 0.0)}, 1.2, 100.0, cfg);
    ASSERT_EQ(spin.frames.size(), 1u);
    EXPECT_DOUBLE_EQ(spin.frames[0].yaw, 1.2);
    EXPECT_NEAR(spin.length, 0.0, 1e-15);
    EXPECT_NEAR(spin.duration, 2.0 + 1.2 / 0.6, 1e-12);

    // ---- the fallback rotation ----
    const MotionPlan fallback = planRotation(makeRobot(0.3, -0.2, 3.0), kPi / 2.0, cfg);
    ASSERT_EQ(fallback.frames.size(), 1u);
    EXPECT_DOUBLE_EQ(fallback.frames[0].x, 0.3);
    EXPECT_DOUBLE_EQ(fallback.frames[0].y, -0.2);
    EXPECT_NEAR(fallback.frames[0].yaw, 3.0 + kPi / 2.0 - 2.0 * kPi, 1e-12);
    EXPECT_NEAR(fallback.length, 0.0, 1e-15);
    EXPECT_NEAR(fallback.duration, 2.0 + (kPi / 2.0) / 0.6, 1e-12);
}

TEST(HelixSimExecutor, FrameObservationCarriesTheFrame) {
    const ExecutorFixture fx;
    const Renderer renderer(fx.room, fx.bvh, fx.config.camera);
    RenderOptions options;
    options.noise = fx.config.noise;
    options.key.seed = 5;
    RenderedFrame frame;
    renderer.render(makeBodyPose(0.2, -0.1, 1.2, 0.4), options, frame);
    OracleModel model(0.1);
    MapperFrame mapper_frame;
    buildMapperFrame(frame, model, &fx.room, 0, 0.0, mapper_frame);

    FrameObservation obs;
    buildFrameObservation(frame, mapper_frame, fx.config.camera, obs);
    ASSERT_GT(obs.points.size(), 100u);
    EXPECT_EQ(obs.points.size(), static_cast<std::size_t>(mapper_frame.numPoints()));
    EXPECT_EQ(obs.num_classes, kNumSun37);
    EXPECT_EQ(obs.alpha.size(), obs.points.size() * kNumSun37);
    EXPECT_EQ(obs.label.size(), obs.points.size());
    EXPECT_EQ(obs.gt_instance.size(), obs.points.size());
    EXPECT_EQ(obs.returns.size(), frame.returns.size());
    EXPECT_EQ(obs.free_directions.size(), frame.free_rays.size());
    EXPECT_EQ(obs.true_hits.size(), static_cast<std::size_t>(frame.num_in_range));
    EXPECT_GE(obs.returns.size(), obs.points.size());
    EXPECT_TRUE(obs.origin.isApprox(frame.origin));
    EXPECT_TRUE(obs.estimated_body_pose.isApprox(obs.body_pose));
    EXPECT_DOUBLE_EQ(obs.range_min, 0.4);
    EXPECT_DOUBLE_EQ(obs.range_max, 4.5);
    EXPECT_TRUE(obs.rendered == &frame);
    EXPECT_TRUE(obs.mapper_frame == &mapper_frame);
    for (std::size_t i = 0; i < obs.points.size(); ++i) {
        // The oracle puts the evidence on the true class.
        ASSERT_EQ(obs.label[i], obs.gt_label[i]);
        const int32_t px = obs.pixel[i];
        ASSERT_GE(px, 0);
        ASSERT_TRUE(obs.points[i].isApprox(frame.point_noisy[px]));
        ASSERT_EQ(obs.gt_instance[i], frame.instance[px]);
    }
    // In the sensor frame every return is in front of the camera, in range.
    const std::vector<Eigen::Vector3f> local = obs.sensorPoints(obs.returns);
    ASSERT_EQ(local.size(), obs.returns.size());
    for (const Eigen::Vector3f& p : local) {
        ASSERT_GT(p.x(), 0.0f);
        ASSERT_GE(p.norm(), 0.4f - 1e-3f);
        ASSERT_LE(p.norm(), 4.5f + 1e-3f);
    }
    // The mount pitch: the boresight looks 20 deg down.
    const Eigen::Vector3d boresight = obs.sensor_rotation.col(0);
    EXPECT_NEAR(-std::asin(boresight.z()), 20.0 * kDeg, 1e-9);
    EXPECT_TRUE((obs.body_pose.linear() * obs.mount_rotation).isApprox(obs.sensor_rotation));
}

TEST(HelixSimExecutor, NoGoalRotatesThreeTimesThenStuck) {
    const ExecutorFixture fx;
    ExecutorConfig exec;
    exec.wall_clock_cap_s = 0.0;
    ScriptedPolicy policy;  // never offers a goal
    CountingObserver observer;
    const RobotPose start = makeRobot(0.0, 0.0, 0.5);
    const ExecutorRun run = runExecutor(fx, exec, policy, start, 1, 2, &observer);

    EXPECT_TRUE(run.stats.stuck);
    EXPECT_EQ(run.stats.stop_reason, "stuck");
    EXPECT_EQ(run.stats.steps, 3);
    EXPECT_EQ(run.stats.fallback_rotations, 3);
    EXPECT_EQ(run.stats.max_consecutive_fallbacks, 3);
    EXPECT_EQ(run.stats.empty_plans, 3);
    EXPECT_EQ(run.stats.goals_executed, 0);
    EXPECT_EQ(run.stats.frames, 4);  // the start frame and one per rotation
    EXPECT_DOUBLE_EQ(run.stats.path_length, 0.0);
    EXPECT_DOUBLE_EQ(run.stats.mean_move_length, 0.0);
    // Each fallback: 2 s of planning and 90 deg at 0.6 rad/s.
    EXPECT_NEAR(run.stats.sim_time, 3.0 * (2.0 + (kPi / 2.0) / 0.6), 1e-9);
    EXPECT_TRUE(run.stats.executed_by_type.empty());
    ASSERT_EQ(run.frames.size(), 4u);
    for (int i = 0; i < 4; ++i) {
        EXPECT_NEAR(wrapAngle(run.frames[i].yaw - (0.5 + i * kPi / 2.0)), 0.0, 1e-9);
        EXPECT_NEAR(run.frames[i].sim_time, i * (2.0 + (kPi / 2.0) / 0.6), 1e-9);
        EXPECT_NEAR(run.frames[i].position.z(), 1.2, 1e-9);
        EXPECT_NEAR(run.frames[i].pitch_down, 20.0 * kDeg, 1e-6);
        EXPECT_FALSE(run.frames[i].has_snapshot);
    }
    EXPECT_NEAR(wrapAngle(run.stats.end.yaw - (0.5 + 3.0 * kPi / 2.0)), 0.0, 1e-9);
    ASSERT_EQ(run.cycles.size(), 3u);
    EXPECT_NE(run.cycles[0].find("\"type\": \"fallback_rotation\""), std::string::npos);
    EXPECT_NE(run.cycles[0].find("\"requested\": null"), std::string::npos);
    EXPECT_NE(run.steps[0].find("\"observed_cells\": null"), std::string::npos);

    // The policy was asked three times and told three times.
    ASSERT_EQ(policy.inputs.size(), 3u);
    ASSERT_EQ(policy.feedback.size(), 3u);
    EXPECT_EQ(policy.feedback[2].executed, -1);
    EXPECT_TRUE(policy.feedback[2].examined.empty());
    // The observer saw every frame once, in order.
    EXPECT_EQ(observer.frames, (std::vector<int>{0, 1, 2, 3}));
    EXPECT_EQ(observer.plan_steps, (std::vector<int>{0, 1, 2, 3}));
    EXPECT_EQ(observer.frames_in_step, (std::vector<int>{0, 0, 0, 0}));
    EXPECT_TRUE(observer.estimate_is_truth);
    for (std::size_t n : observer.points) {
        EXPECT_GT(n, 0u);
    }
    // Rotating on the spot still sees the room.
    EXPECT_GT(run.result.c_s, run.frames[0].c_s);
    EXPECT_EQ(run.result.frames, 4);
}

TEST(HelixSimExecutor, AFallbackBetweenGoalsDoesNotEndTheEpisode) {
    const ExecutorFixture fx;
    ExecutorConfig exec;
    exec.wall_clock_cap_s = 0.0;
    exec.budget_steps = 6;
    ScriptedPolicy policy;
    // Two empty plans, a goal, two empty plans, a goal: never three in a row.
    const std::vector<Goal> none;
    policy.script = {none, none, {makeGoal(0.5, 0.0, 0.0, "a")}, none, none,
                     {makeGoal(-0.5, 0.0, 0.0, "a")}};
    const ExecutorRun run = runExecutor(fx, exec, policy, makeRobot(0.0, 0.0, 0.0), 1, 2);
    EXPECT_FALSE(run.stats.stuck);
    EXPECT_EQ(run.stats.stop_reason, "budget_steps");
    EXPECT_EQ(run.stats.steps, 6);
    EXPECT_EQ(run.stats.fallback_rotations, 4);
    EXPECT_EQ(run.stats.max_consecutive_fallbacks, 2);
    EXPECT_EQ(run.stats.goals_executed, 2);
    EXPECT_NEAR(run.stats.path_length, 1.5, 1e-9);
    EXPECT_NEAR(run.stats.mean_move_length, 0.75, 1e-9);
}

TEST(HelixSimExecutor, ScriptedEpisodeCountsClockAndBudget) {
    const ExecutorFixture fx;
    ExecutorConfig exec;
    exec.wall_clock_cap_s = 0.0;
    exec.budget_path = 4.2;
    ScriptedPolicy policy;
    const Goal outside = makeGoal(5.0, 0.0, 0.0, "far");  // outside the mask
    const Goal east = makeGoal(1.0, 0.0, kPi / 2.0, "a", 0.9);
    const Goal west = makeGoal(-1.0, 0.0, -kPi / 2.0, "b", 0.4);
    policy.script = {{outside, east, west}, {outside, west, east}, {outside, east, west}};
    CountingObserver observer;
    int layers = 42;  // stands for the planner's extra layers
    const ExecutorRun run = runExecutor(fx, exec, policy, makeRobot(0.0, 0.0, 0.0), 1, 2, &observer, &layers);

    // Moves: 1.0 m east, 2.0 m west, then 1.2 of 2.0 m east (cut by the 4.2 m budget).
    EXPECT_EQ(run.stats.stop_reason, "budget_path");
    EXPECT_FALSE(run.stats.stuck);
    EXPECT_EQ(run.stats.steps, 3);
    EXPECT_EQ(run.stats.goals_offered, 9);
    EXPECT_EQ(run.stats.goals_examined, 6);
    EXPECT_EQ(run.stats.goals_executed, 3);
    EXPECT_EQ(run.stats.moves, 3);
    EXPECT_EQ(run.stats.snaps, 0);
    EXPECT_EQ(run.stats.fallback_rotations, 0);
    EXPECT_EQ(run.stats.truncated_moves, 1);
    EXPECT_EQ(run.stats.rejected[static_cast<int>(RejectReason::NOT_NAVIGABLE)], 3);
    EXPECT_EQ(run.stats.rejected[static_cast<int>(RejectReason::UNREACHABLE)], 0);
    EXPECT_EQ(run.stats.rejected[static_cast<int>(RejectReason::STALL)], 0);
    ASSERT_EQ(run.stats.executed_by_type.size(), 2u);
    EXPECT_EQ(run.stats.executed_by_type.at("a"), 2);
    EXPECT_EQ(run.stats.executed_by_type.at("b"), 1);
    EXPECT_NEAR(run.stats.path_length, 4.2, 1e-9);
    EXPECT_NEAR(run.stats.mean_move_length, 1.4, 1e-9);
    // Clock: turns of 90, 180 and 0.6 * 180 deg.
    const double turn3 = (1.2 / 2.0) * kPi;
    const double t1 = 2.0 + 1.0 / 0.5 + (kPi / 2.0) / 0.6;
    const double t2 = 2.0 + 2.0 / 0.5 + kPi / 0.6;
    const double t3 = 2.0 + 1.2 / 0.5 + turn3 / 0.6;
    EXPECT_NEAR(run.stats.sim_time, t1 + t2 + t3, 1e-9);
    EXPECT_NEAR(run.stats.end.x, -1.0 + 1.2, 1e-9);
    EXPECT_NEAR(run.stats.end.y, 0.0, 1e-9);

    // Frames: start; 0.5, 1.0; 0.5 .. 2.0; 0.5, 1.0, 1.2.
    EXPECT_EQ(run.stats.frames, 10);
    ASSERT_EQ(run.frames.size(), 10u);
    const double want_path[10] = {0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.2};
    const double want_x[10] = {0.0, 0.5, 1.0, 0.5, 0.0, -0.5, -1.0, -0.5, 0.0, 0.2};
    for (int i = 0; i < 10; ++i) {
        EXPECT_NEAR(run.frames[i].path_length, want_path[i], 1e-9) << i;
        // The sensor sits on the body origin: its xy is the robot's.
        EXPECT_NEAR(run.frames[i].position.x(), want_x[i], 1e-6) << i;
        EXPECT_NEAR(run.frames[i].position.y(), 0.0, 1e-6) << i;
        if (i > 0) {
            EXPECT_GT(run.frames[i].sim_time, run.frames[i - 1].sim_time);
            EXPECT_GE(run.frames[i].c_s, run.frames[i - 1].c_s);
        }
    }
    EXPECT_NEAR(run.frames[2].yaw, kPi / 2.0, 1e-9);       // the goal yaw at the goal
    EXPECT_NEAR(run.frames[1].yaw, kPi / 4.0, 1e-9);       // half way there
    EXPECT_NEAR(run.frames[2].sim_time, t1, 1e-9);
    EXPECT_NEAR(run.frames[3].sim_time, t1 + 2.0 + 0.5 / 0.5 + (kPi / 4.0) / 0.6, 1e-9);
    EXPECT_NEAR(run.frames[6].sim_time, t1 + t2, 1e-9);
    EXPECT_NEAR(run.frames[9].sim_time, t1 + t2 + t3, 1e-9);
    // Noise keys: (planning step, frame in the step).
    EXPECT_EQ(observer.plan_steps, (std::vector<int>{0, 1, 1, 2, 2, 2, 2, 3, 3, 3}));
    EXPECT_EQ(observer.frames_in_step, (std::vector<int>{0, 0, 1, 0, 1, 2, 3, 0, 1, 2}));
    EXPECT_EQ(run.frames[5].noise_step, 2);
    EXPECT_EQ(run.frames[5].noise_frame, 2);
    EXPECT_NEAR(observer.path[9], 4.2, 1e-9);

    // ---- what the policy saw ----
    ASSERT_EQ(policy.inputs.size(), 3u);
    for (int i = 0; i < 3; ++i) {
        const PolicyInput& in = policy.inputs[i];
        EXPECT_EQ(in.step, i + 1);
        EXPECT_EQ(in.remaining_steps, 30 - i);
        EXPECT_TRUE(in.map != nullptr);
        EXPECT_TRUE(in.snapshot != nullptr);
        EXPECT_TRUE(in.rng != nullptr);
        EXPECT_TRUE(in.extra == &layers);
        EXPECT_GT(policy.map_cells[i], 0u);  // the view is rebuilt before every plan
        EXPECT_DOUBLE_EQ(in.pose.z, 1.2);
    }
    EXPECT_GT(policy.map_cells[1], policy.map_cells[0]);
    EXPECT_NEAR(policy.inputs[1].pose.x, 1.0, 1e-9);
    EXPECT_NEAR(policy.inputs[1].pose.yaw, kPi / 2.0, 1e-9);
    EXPECT_NEAR(policy.inputs[1].sim_time, t1, 1e-9);
    EXPECT_NEAR(policy.inputs[1].path_length, 1.0, 1e-9);
    EXPECT_NEAR(policy.inputs[1].remaining_path, 3.2, 1e-9);
    EXPECT_NEAR(policy.inputs[2].pose.x, -1.0, 1e-9);
    // ---- what the policy was told ----
    ASSERT_EQ(policy.feedback.size(), 3u);
    EXPECT_EQ(policy.feedback[0].executed, 1);
    EXPECT_EQ(policy.feedback[0].num_goals, 3);
    EXPECT_EQ(policy.feedback[0].examined, (std::vector<std::string>{"not_navigable", ""}));
    EXPECT_EQ(policy.feedback[0].executed_goal.type, "a");
    EXPECT_NEAR(policy.feedback[0].path_length, 1.0, 1e-9);
    EXPECT_FALSE(policy.feedback[0].truncated);
    EXPECT_TRUE(policy.feedback[2].truncated);
    EXPECT_NEAR(policy.feedback[2].pose.x, 0.2, 1e-9);

    // ---- records ----
    ASSERT_EQ(run.cycles.size(), 3u);
    JsonValue cycle;
    std::string error;
    ASSERT_TRUE(parseJson(run.cycles[2], cycle, &error)) << error;
    EXPECT_DOUBLE_EQ(cycle.find("step")->number, 3.0);
    EXPECT_DOUBLE_EQ(cycle.find("executed")->number, 1.0);
    EXPECT_NEAR(cycle.find("planned_length")->number, 2.0, 1e-4);
    EXPECT_NEAR(cycle.find("move_length")->number, 1.2, 1e-4);
    EXPECT_NEAR(cycle.find("path_length")->number, 4.2, 1e-4);
    EXPECT_DOUBLE_EQ(cycle.find("frames")->number, 3.0);
    EXPECT_DOUBLE_EQ(cycle.find("rejected")->find("not_navigable")->number, 1.0);
    EXPECT_NEAR(cycle.find("c_s")->number, run.result.c_s, 1e-6);
    JsonValue doc;
    ASSERT_TRUE(parseJson(executorStatsJson(run.stats), doc, &error)) << error;
    EXPECT_EQ(doc.find("stop_reason")->string, "budget_path");
    EXPECT_DOUBLE_EQ(doc.find("steps")->number, 3.0);
    EXPECT_DOUBLE_EQ(doc.find("executed_by_type")->find("a")->number, 2.0);
    EXPECT_DOUBLE_EQ(doc.find("rejected_by_reason")->find("not_navigable")->number, 3.0);
    EXPECT_NEAR(doc.find("mean_move_length")->number, 1.4, 1e-4);
    ASSERT_TRUE(parseJson(executorTimingJson(run.stats), doc, &error)) << error;
    // The episode result agrees with the executor.
    EXPECT_EQ(run.result.frames, 10);
    EXPECT_NEAR(run.result.path_length, 4.2, 1e-9);
    EXPECT_NEAR(run.result.sim_time, run.stats.sim_time, 1e-9);
    EXPECT_TRUE(run.result.snapshot_matches);
}

TEST(HelixSimExecutor, StepBudgetEndsAnEpisodeOfTurns) {
    const ExecutorFixture fx;
    ExecutorConfig exec;
    exec.wall_clock_cap_s = 0.0;
    exec.budget_steps = 4;
    ScriptedPolicy policy;
    // Turn 30 deg in place, alternately left and back.
    policy.script = {{makeGoal(0.0, 0.0, 30.0 * kDeg, "turn")}, {makeGoal(0.0, 0.0, 0.0, "turn")},
                     {makeGoal(0.0, 0.0, 30.0 * kDeg, "turn")}, {makeGoal(0.0, 0.0, 0.0, "turn")}};
    const ExecutorRun run = runExecutor(fx, exec, policy, makeRobot(0.0, 0.0, 0.0), 1, 2);
    EXPECT_EQ(run.stats.stop_reason, "budget_steps");
    EXPECT_EQ(run.stats.steps, 4);
    EXPECT_EQ(run.stats.goals_executed, 4);
    EXPECT_EQ(run.stats.moves, 0);
    EXPECT_EQ(run.stats.frames, 5);
    EXPECT_DOUBLE_EQ(run.stats.path_length, 0.0);
    EXPECT_NEAR(run.stats.sim_time, 4.0 * (2.0 + (30.0 * kDeg) / 0.6), 1e-9);
    EXPECT_EQ(run.stats.executed_by_type.at("turn"), 4);
    ASSERT_EQ(policy.inputs.size(), 4u);
    EXPECT_EQ(policy.inputs[3].remaining_steps, 1);
}

// Amendment A5: every planned episode starts with the same in-place 360 deg
// scan. The first frame is the usual start frame; N - 1 frames follow at the
// yaw offsets 360 k / N, all at path length 0, the turns on the clock; the
// robot turns back to the start yaw without a frame; then step 1 plans.
TEST(HelixSimExecutor, StartPanoramaScansOnTheSpotBeforeTheFirstStep) {
    const ExecutorFixture fx;
    const double yaw0 = 0.3;
    const RobotPose start = makeRobot(-0.2, 0.1, yaw0);
    const double t_quarter = (kPi / 2.0) / 0.6;  // 90 deg at 0.6 rad/s
    auto runWith = [&](int frames, CountingObserver* observer, ScriptedPolicy& policy) {
        ExecutorConfig exec;
        exec.wall_clock_cap_s = 0.0;
        exec.budget_steps = 1;
        exec.start_panorama_frames = frames;
        policy.script = {{makeGoal(0.8, 0.1, yaw0, "east")}};  // 1.0 m, no turn
        return runExecutor(fx, exec, policy, start, 1, 2, observer);
    };
    CountingObserver seen4, seen1;
    ScriptedPolicy policy4, policy1;
    const ExecutorRun four = runWith(4, &seen4, policy4);
    const ExecutorRun one = runWith(1, &seen1, policy1);

    // ---- the panorama: 4 frames on the spot, then 1 m in 2 frames ----
    ASSERT_EQ(four.frames.size(), 6u);
    EXPECT_EQ(four.stats.frames, 6);
    EXPECT_EQ(four.stats.steps, 1);  // the panorama is not a planning step
    for (int k = 0; k < 4; ++k) {
        SCOPED_TRACE(k);
        const StepRecord& f = four.frames[static_cast<std::size_t>(k)];
        EXPECT_NEAR(wrapAngle(f.yaw - (yaw0 + k * kPi / 2.0)), 0.0, 1e-9);
        EXPECT_NEAR(f.position.x(), -0.2, 1e-9);
        EXPECT_NEAR(f.position.y(), 0.1, 1e-9);
        EXPECT_DOUBLE_EQ(f.path_length, 0.0);
        EXPECT_NEAR(f.sim_time, k * t_quarter, 1e-9);
        EXPECT_EQ(f.noise_step, 0);
        EXPECT_EQ(f.noise_frame, k);
        EXPECT_EQ(f.type, "panorama");
        EXPECT_NE(four.steps[static_cast<std::size_t>(k)].find("\"type\": \"panorama\""),
                  std::string::npos);
    }
    for (std::size_t k = 4; k < 6; ++k) {
        EXPECT_TRUE(four.frames[k].type.empty());
        EXPECT_EQ(four.steps[k].find("\"type\""), std::string::npos);
    }
    EXPECT_EQ(seen4.plan_steps, (std::vector<int>{0, 0, 0, 0, 1, 1}));
    EXPECT_EQ(seen4.frames_in_step, (std::vector<int>{0, 1, 2, 3, 0, 1}));
    // The turn back to the start yaw costs one more quarter, no frame.
    EXPECT_EQ(four.stats.panorama_frames, 4);
    EXPECT_NEAR(four.stats.panorama_sim_time, 4.0 * t_quarter, 1e-9);
    EXPECT_DOUBLE_EQ(four.stats.panorama_c_s, four.frames[3].c_s);
    EXPECT_DOUBLE_EQ(four.stats.panorama_c_m, four.frames[3].c_m);
    EXPECT_DOUBLE_EQ(four.stats.panorama_k, four.frames[3].k);
    EXPECT_GT(four.stats.panorama_c_s, four.frames[0].c_s);  // the scan sees more
    // Step 1 plans at the start pose and yaw, after the panorama.
    ASSERT_EQ(policy4.inputs.size(), 1u);
    EXPECT_NEAR(policy4.inputs[0].sim_time, 4.0 * t_quarter, 1e-9);
    EXPECT_DOUBLE_EQ(policy4.inputs[0].path_length, 0.0);
    EXPECT_NEAR(policy4.inputs[0].pose.yaw, yaw0, 1e-12);
    EXPECT_EQ(policy4.inputs[0].step, 1);
    EXPECT_EQ(policy4.inputs[0].remaining_steps, 1);
    EXPECT_NEAR(four.frames[5].sim_time, 4.0 * t_quarter + 2.0 + 1.0 / 0.5, 1e-9);
    EXPECT_NEAR(four.stats.sim_time, 4.0 * t_quarter + 2.0 + 1.0 / 0.5, 1e-9);
    EXPECT_NEAR(four.stats.path_length, 1.0, 1e-9);
    JsonValue doc;
    std::string error;
    ASSERT_TRUE(parseJson(panoramaJson(four.stats), doc, &error)) << error;
    EXPECT_DOUBLE_EQ(doc.find("frames")->number, 4.0);
    EXPECT_NEAR(doc.find("c_s_after")->number, four.frames[3].c_s, 1e-6);
    EXPECT_NEAR(doc.find("c_m_after")->number, four.frames[3].c_m, 1e-6);
    EXPECT_NEAR(doc.find("sim_time")->number, 4.0 * t_quarter, 1e-4);

    // ---- one frame: the episode as before the amendment ----
    ASSERT_EQ(one.frames.size(), 3u);
    EXPECT_EQ(one.stats.panorama_frames, 1);
    EXPECT_DOUBLE_EQ(one.stats.panorama_sim_time, 0.0);
    EXPECT_DOUBLE_EQ(one.stats.panorama_c_s, one.frames[0].c_s);
    for (const std::string& line : one.steps) {
        EXPECT_EQ(line.find("\"type\""), std::string::npos);
    }
    EXPECT_NEAR(one.stats.sim_time, 2.0 + 1.0 / 0.5, 1e-9);
    // The start frame is the same frame in both.
    EXPECT_DOUBLE_EQ(one.frames[0].c_s, four.frames[0].c_s);
    EXPECT_DOUBLE_EQ(one.frames[0].c_m, four.frames[0].c_m);
    EXPECT_EQ(one.frames[0].returns, four.frames[0].returns);
    // An odd count: 3 frames, 120 deg apart.
    CountingObserver seen3;
    ScriptedPolicy policy3;
    const ExecutorRun three = runWith(3, &seen3, policy3);
    ASSERT_GE(three.frames.size(), 3u);
    EXPECT_NEAR(wrapAngle(three.frames[2].yaw - (yaw0 + 4.0 * kPi / 3.0)), 0.0, 1e-9);
    EXPECT_NEAR(three.stats.panorama_sim_time, 2.0 * kPi / 0.6, 1e-9);
}

// Amendment A7: when the last plan of the max_fallbacks fallback steps (the
// stop window) offered no goal and every goal refused in the window was a
// stall, the episode ends as "no_goal" (nothing left to explore, a completed
// episode); "stuck" stays for goals offered and refused.
TEST(HelixSimExecutor, NoGoalIsToldApartFromStuck) {
    const ExecutorFixture fx;
    ExecutorConfig exec;
    exec.wall_clock_cap_s = 0.0;
    exec.no_goal_stop = true;
    const RobotPose start = makeRobot(0.0, 0.0, 0.5);
    const std::vector<Goal> none;
    const std::vector<Goal> refused = {makeGoal(5.0, 0.0, 0.0, "far")};  // outside the mask

    ScriptedPolicy silent;  // never offers a goal
    const ExecutorRun a = runExecutor(fx, exec, silent, start, 1, 2);
    EXPECT_EQ(a.stats.stop_reason, "no_goal");
    EXPECT_FALSE(a.stats.stuck);
    EXPECT_EQ(a.stats.steps, 3);
    EXPECT_EQ(a.stats.fallback_rotations, 3);
    EXPECT_EQ(a.stats.empty_plans, 3);

    ScriptedPolicy refusing;
    refusing.script = {refused};
    const ExecutorRun b = runExecutor(fx, exec, refusing, start, 1, 2);
    EXPECT_EQ(b.stats.stop_reason, "stuck");
    EXPECT_TRUE(b.stats.stuck);
    EXPECT_EQ(b.stats.steps, 3);
    EXPECT_EQ(b.stats.empty_plans, 0);

    // A refused goal among the last three: stuck. Three empty plans in a row
    // after it: no_goal.
    ScriptedPolicy mixed;
    mixed.script = {none, refused, none};
    const ExecutorRun c = runExecutor(fx, exec, mixed, start, 1, 2);
    EXPECT_EQ(c.stats.stop_reason, "stuck");
    EXPECT_EQ(c.stats.steps, 3);
    ScriptedPolicy late;
    late.script = {refused, none, none, none};
    exec.max_fallbacks = 4;
    const ExecutorRun d = runExecutor(fx, exec, late, start, 1, 2);
    EXPECT_EQ(d.stats.stop_reason, "stuck");  // 4 fallbacks, only 3 of them empty
    EXPECT_EQ(d.stats.steps, 4);
    exec.max_fallbacks = 3;
    ScriptedPolicy later;
    later.script = {refused, none, none, none};
    const ExecutorRun e = runExecutor(fx, exec, later, start, 1, 2);
    EXPECT_EQ(e.stats.stop_reason, "stuck");  // step 3 ends it: refused, empty, empty
    EXPECT_EQ(e.stats.steps, 3);
    ScriptedPolicy recovered;
    recovered.script = {refused, {makeGoal(0.5, 0.0, 0.0, "a")}, none, none, none};
    const ExecutorRun f = runExecutor(fx, exec, recovered, start, 1, 2);
    EXPECT_EQ(f.stats.stop_reason, "no_goal");
    EXPECT_EQ(f.stats.steps, 5);

    // A goal refused as a stall in the window (the robot is already there: a
    // last target the target memory then blocks) and an empty last plan:
    // nothing is left to explore, no_goal.
    const std::vector<Goal> here = {makeGoal(0.0, 0.0, 0.5, "here")};  // the start pose
    ScriptedPolicy stalled;
    stalled.script = {here, none, none};
    const ExecutorRun h = runExecutor(fx, exec, stalled, start, 1, 2);
    EXPECT_EQ(h.stats.stop_reason, "no_goal");
    EXPECT_FALSE(h.stats.stuck);
    EXPECT_EQ(h.stats.steps, 3);
    EXPECT_EQ(h.stats.rejected[static_cast<int>(RejectReason::STALL)], 1);
    ScriptedPolicy stalled_late;  // the stall in the middle of the window
    stalled_late.script = {none, {makeGoal(0.0, 0.0, 0.5 + kPi / 2.0, "here")}, none};
    const ExecutorRun h2 = runExecutor(fx, exec, stalled_late, start, 1, 2);
    EXPECT_EQ(h2.stats.stop_reason, "no_goal");
    EXPECT_EQ(h2.stats.rejected[static_cast<int>(RejectReason::STALL)], 1);
    // The last plan still offers a goal (a stall again): stuck.
    ScriptedPolicy insisting;
    insisting.script = {none, none, {makeGoal(0.0, 0.0, 0.5 + kPi, "here")}};
    const ExecutorRun i = runExecutor(fx, exec, insisting, start, 1, 2);
    EXPECT_EQ(i.stats.stop_reason, "stuck");
    EXPECT_EQ(i.stats.rejected[static_cast<int>(RejectReason::STALL)], 1);
    // A stall and a goal refused as not navigable in the window: stuck.
    ScriptedPolicy both;
    both.script = {here, refused, none};
    const ExecutorRun j = runExecutor(fx, exec, both, start, 1, 2);
    EXPECT_EQ(j.stats.stop_reason, "stuck");
    // A refusal before an executed goal does not count in the later window:
    // not navigable, the move, then the same goal again (now a stall), empty.
    ScriptedPolicy earlier;
    const std::vector<Goal> east = {makeGoal(0.5, 0.0, 0.0, "a")};
    earlier.script = {refused, east, east, none, none};
    const ExecutorRun k = runExecutor(fx, exec, earlier, start, 1, 2);
    EXPECT_EQ(k.stats.stop_reason, "no_goal");
    EXPECT_EQ(k.stats.steps, 5);
    EXPECT_EQ(k.stats.rejected[static_cast<int>(RejectReason::NOT_NAVIGABLE)], 1);
    EXPECT_EQ(k.stats.rejected[static_cast<int>(RejectReason::STALL)], 1);

    // Switched off: every such stop is "stuck", as before.
    exec.no_goal_stop = false;
    ScriptedPolicy silent_again;
    const ExecutorRun g = runExecutor(fx, exec, silent_again, start, 1, 2);
    EXPECT_EQ(g.stats.stop_reason, "stuck");
    EXPECT_TRUE(g.stats.stuck);
    // The trajectory does not depend on the label.
    EXPECT_EQ(a.steps, g.steps);
    EXPECT_EQ(a.cycles, g.cycles);
}

// Turning on the spot is free on the path axis. After the start panorama the
// frames of a step that moves 0 m (a goal that only turns, a fallback
// rotation) add to C_s but not to C_s without zero-path frames, whose integral
// is cov_rate_no_zero_path: the 270 deg the stop window of a no_goal stop
// turns earns nothing there. The panorama frames count in both curves.
TEST(HelixSimExecutor, ZeroPathFramesEarnNothingOnTheCheckCurve) {
    const ExecutorFixture fx;
    ExecutorConfig exec;
    exec.wall_clock_cap_s = 0.0;
    exec.start_panorama_frames = 4;
    exec.no_goal_stop = true;
    const RobotPose start = makeRobot(-0.5, 0.0, 0.0);
    const std::vector<Goal> none;
    ScriptedPolicy policy;  // 1.0 m east, a quarter turn on the spot, then nothing
    policy.script = {{makeGoal(0.5, 0.0, 0.0, "east")}, {makeGoal(0.5, 0.0, kPi / 2.0, "turn")},
                     none, none, none};
    const ExecutorRun run = runExecutor(fx, exec, policy, start, 1, 2);
    EXPECT_EQ(run.stats.stop_reason, "no_goal");
    EXPECT_EQ(run.stats.steps, 5);
    // Frames: 4 of the panorama, 2 of the move (0.5 and 1.0 m), the turn, 3 fallbacks.
    ASSERT_EQ(run.frames.size(), 10u);
    const std::vector<bool> zero = {false, false, false, false, false,
                                    false, true,  true,  true,  true};
    double gain = 0.0;
    for (std::size_t i = 0; i < run.frames.size(); ++i) {
        SCOPED_TRACE(i);
        const StepRecord& f = run.frames[i];
        EXPECT_EQ(f.zero_path, zero[i]);
        EXPECT_EQ(run.steps[i].find("\"zero_path\": true") != std::string::npos, zero[i]);
        EXPECT_NE(run.steps[i].find("\"c_s_no_zero_path\": "), std::string::npos);
        EXPECT_LE(f.c_s_no_zero_path, f.c_s + 1e-12);
        if (zero[i]) {
            EXPECT_DOUBLE_EQ(f.c_s_no_zero_path, run.frames[i - 1].c_s_no_zero_path);
            gain += f.c_s - run.frames[i - 1].c_s;
        } else {
            EXPECT_DOUBLE_EQ(f.c_s_no_zero_path, f.c_s);  // nothing left out yet
        }
    }
    EXPECT_GT(gain, 0.0);  // turning on the spot sees more of the room
    const EpisodeResult& r = run.result;
    EXPECT_EQ(r.zero_path_frames, 4);
    EXPECT_NEAR(r.zero_path_c_s_gain, gain, 1e-12);
    EXPECT_DOUBLE_EQ(r.c_s_no_zero_path, run.frames[5].c_s);
    EXPECT_NEAR(r.c_s - r.c_s_no_zero_path, gain, 1e-12);  // no move saw those voxels again
    // The curves part at 1.0 m and both are held to B.
    std::vector<double> length;
    std::vector<double> c_s_no_zero_path;
    for (const StepRecord& f : run.frames) {
        length.push_back(f.path_length);
        c_s_no_zero_path.push_back(f.c_s_no_zero_path);
    }
    EXPECT_DOUBLE_EQ(r.cov_rate_no_zero_path,
                     pathAverage(length, c_s_no_zero_path, exec.budget_path, 0.0));
    EXPECT_NEAR(r.cov_rate - r.cov_rate_no_zero_path,
                gain * (exec.budget_path - 1.0) / exec.budget_path, 1e-9);
    JsonValue doc;
    std::string error;
    ASSERT_TRUE(parseJson(resultJson(r), doc, &error)) << error;
    EXPECT_NEAR(doc.find("cov_rate_no_zero_path")->number, r.cov_rate_no_zero_path, 1e-6);
    EXPECT_NEAR(doc.find("c_s_no_zero_path")->number, r.c_s_no_zero_path, 1e-6);
    EXPECT_NEAR(doc.find("zero_path_c_s_gain")->number, gain, 1e-6);
    EXPECT_DOUBLE_EQ(doc.find("zero_path_frames")->number, 4.0);

    // Moves only: the two curves are one.
    exec.budget_steps = 2;
    ScriptedPolicy mover;
    mover.script = {{makeGoal(0.5, 0.0, 0.0, "east")}, {makeGoal(-0.5, 0.0, kPi, "west")}};
    const ExecutorRun moved = runExecutor(fx, exec, mover, start, 1, 2);
    EXPECT_EQ(moved.result.zero_path_frames, 0);
    EXPECT_DOUBLE_EQ(moved.result.zero_path_c_s_gain, 0.0);
    EXPECT_DOUBLE_EQ(moved.result.cov_rate_no_zero_path, moved.result.cov_rate);
    EXPECT_DOUBLE_EQ(moved.result.c_s_no_zero_path, moved.result.c_s);
}

// A frozen copy of the tool is not in a git tree: HELIX_SIM_GIT_HASH, when
// set, is the git state of the result.
TEST(HelixSimEpisode, GitStateComesFromTheEnvironmentWhenSet) {
    std::string hash;
    bool dirty = true;
    parseGitHashValue("0123abc", hash, dirty);
    EXPECT_EQ(hash, "0123abc");
    EXPECT_FALSE(dirty);
    parseGitHashValue("0123abc+dirty", hash, dirty);
    EXPECT_EQ(hash, "0123abc");
    EXPECT_TRUE(dirty);
    parseGitHashValue("+dirty", hash, dirty);  // no hash in front: kept as given
    EXPECT_EQ(hash, "+dirty");
    EXPECT_FALSE(dirty);

    const char* before = std::getenv(kGitHashVariable);
    const std::string saved = before != nullptr ? before : "";
    const bool was_set = before != nullptr;
    ASSERT_EQ(setenv(kGitHashVariable, "feedbeef+dirty", 1), 0);
    std::string source;
    readGitState(sourcePath("config"), hash, dirty, &source);
    EXPECT_EQ(hash, "feedbeef");
    EXPECT_TRUE(dirty);
    EXPECT_EQ(source, "environment");
    Provenance provenance;
    provenance.git_hash = hash;
    provenance.git_dirty = dirty;
    provenance.git_source = source;
    JsonValue doc;
    std::string error;
    ASSERT_TRUE(parseJson(provenanceJson(provenance), doc, &error)) << error;
    EXPECT_EQ(doc.find("git_hash")->string, "feedbeef");
    EXPECT_TRUE(doc.find("git_dirty")->boolean);
    EXPECT_EQ(doc.find("git_hash_source")->string, "environment");

    // Empty: the git tree of the directory decides.
    ASSERT_EQ(setenv(kGitHashVariable, "", 1), 0);
    TempDir tmp;
    readGitState(tmp.path, hash, dirty, &source);
    EXPECT_EQ(hash, "unknown");
    EXPECT_EQ(source, "unknown");
    readGitState(sourcePath("config"), hash, dirty, &source);
    EXPECT_EQ(source, "git");
    EXPECT_EQ(hash.size(), 40u);
    if (was_set) {
        setenv(kGitHashVariable, saved.c_str(), 1);
    } else {
        unsetenv(kGitHashVariable);
    }
}

TEST(HelixSimExecutor, RandomEpisodeIsDeterministic) {
    const ExecutorFixture fx;
    ExecutorConfig exec;
    exec.wall_clock_cap_s = 0.0;
    exec.budget_path = 3.0;
    const RobotPose start = makeRobot(0.3, -0.2, 1.0);
    RandomPolicy pa, pb, pc, pd;
    const ExecutorRun a = runExecutor(fx, exec, pa, start, 1, 77);
    const ExecutorRun b = runExecutor(fx, exec, pb, start, 1, 77);
    const ExecutorRun c = runExecutor(fx, exec, pc, start, 1, 78);  // another policy stream
    const ExecutorRun d = runExecutor(fx, exec, pd, start, 2, 77);  // another depth noise

    EXPECT_EQ(a.stats.stop_reason, "budget_path");
    EXPECT_NEAR(a.stats.path_length, 3.0, 1e-9);
    EXPECT_GT(a.stats.goals_executed, 0);
    EXPECT_EQ(a.stats.executed_by_type.at("random"), a.stats.goals_executed);
    EXPECT_EQ(a.stats.goals_offered, 64 * a.stats.steps);
    // Same seeds: the same bytes.
    EXPECT_EQ(a.cycles, b.cycles);
    EXPECT_EQ(a.steps, b.steps);
    EXPECT_EQ(executorStatsJson(a.stats), executorStatsJson(b.stats));
    EXPECT_EQ(resultJson(a.result), resultJson(b.result));
    // Another policy stream: another path.
    EXPECT_NE(a.cycles, c.cycles);
    // Another depth-noise seed: the same goals (the policy ignores the map), other maps.
    ASSERT_EQ(a.frames.size(), d.frames.size());
    EXPECT_NEAR(a.stats.end.x, d.stats.end.x, 1e-12);
    EXPECT_NEAR(a.stats.sim_time, d.stats.sim_time, 1e-12);
    EXPECT_NE(a.steps, d.steps);
    // Every executed goal was within 3 m and in the mask; the robot never left it.
    for (const StepRecord& s : a.frames) {
        EXPECT_TRUE(fx.grid.isNavigableAt(s.position.x(), s.position.y()));
    }
}

// =============================================================================
// Shared layers: odometry drift, free space, object layer
// =============================================================================

namespace {

SimConfig protocolSimConfig() {
    SimConfig c;
    std::string error;
    EXPECT_TRUE(loadSimConfig(sourcePath("config/helix_sim_scannet.yaml"), c, &error)) << error;
    return c;
}

/// Append an axis-aligned box [lo, hi] of one class and one instance to a
/// scene (top and four sides, normals pointing out of the box).
void addBox(Scene& scene, const Eigen::Vector3f& lo, const Eigen::Vector3f& hi, uint8_t label,
            int instance) {
    auto quad = [&](const Eigen::Vector3f& a, const Eigen::Vector3f& b, const Eigen::Vector3f& c,
                    const Eigen::Vector3f& d) {
        const int32_t base = static_cast<int32_t>(scene.vertices.size());
        scene.vertices.push_back(a);
        scene.vertices.push_back(b);
        scene.vertices.push_back(c);
        scene.vertices.push_back(d);
        for (int k = 0; k < 4; ++k) {
            scene.vertex_sun37.push_back(label);
            scene.vertex_nyu40.push_back(static_cast<uint16_t>(label + 1));
            scene.vertex_instance.push_back(instance);
            scene.colors.push_back({120, 60, 20});
        }
        scene.faces.push_back({base, base + 1, base + 2});
        scene.faces.push_back({base, base + 2, base + 3});
    };
    using V = Eigen::Vector3f;
    const float x0 = lo.x(), y0 = lo.y(), z0 = lo.z(), x1 = hi.x(), y1 = hi.y(), z1 = hi.z();
    quad(V(x0, y0, z1), V(x1, y0, z1), V(x1, y1, z1), V(x0, y1, z1));  // top
    quad(V(x0, y0, z0), V(x1, y0, z0), V(x1, y0, z1), V(x0, y0, z1));  // -y side
    quad(V(x1, y1, z0), V(x0, y1, z0), V(x0, y1, z1), V(x1, y1, z1));  // +y side
    quad(V(x0, y1, z0), V(x0, y0, z0), V(x0, y0, z1), V(x0, y1, z1));  // -x side
    quad(V(x1, y0, z0), V(x1, y1, z0), V(x1, y1, z1), V(x1, y0, z1));  // +x side
    SceneInstance record;
    record.object_id = instance;
    record.raw_label = "box";
    record.sun37 = label;
    record.nyu40 = label + 1;
    record.num_vertices = 20;
    record.centroid = 0.5f * (lo + hi);
    record.bbox_min = lo;
    record.bbox_max = hi;
    scene.instances.push_back(record);
    scene.computeBounds();
}

/// The executor test room with one chair-class box near the +x wall.
struct ObjectRoomFixture : ExecutorFixture {
    Eigen::Vector3f box_lo = Eigen::Vector3f(1.2f, -0.3f, 0.02f);
    Eigen::Vector3f box_hi = Eigen::Vector3f(1.8f, 0.3f, 0.8f);

    ObjectRoomFixture() {
        addBox(room, box_lo, box_hi, 4, 50);
        bvh.build(room.vertices, room.faces);
        std::vector<SurfaceSample> samples;
        sampleSurface(room, 0.02, 11, samples);
        buildGtVoxels(samples, 0.05, 0.9, voxels);
        for (auto& v : voxels.voxels) {
            v.flags |= kVoxelObservable;
        }
        // The navigable mask keeps clear of the box: x in [-1.5, 0.7).
        grid = makeFineGrid(-30, -20, 44, 40);
    }
};

/// The protocol layers at a drift level. `correct_always` lets every
/// re-observation correct the pose estimate (the protocol corrects on loop
/// closures only, which a short test episode does not reach).
LayersConfig testLayersConfig(double q_xy, bool correct_always = false) {
    SimConfig config = protocolSimConfig();
    config.drift_q_xy = q_xy;
    if (correct_always) {
        config.objects_overrides.emplace_back("correct_robot_min_drift_var", "0.0");
    }
    LayersConfig layers;
    std::string error;
    EXPECT_TRUE(layersConfigFrom(config, layers, &error)) << error;
    return layers;
}

double variance(const std::vector<double>& values, double* mean_out = nullptr) {
    double mean = 0.0;
    for (double v : values) {
        mean += v;
    }
    mean /= static_cast<double>(values.size());
    double var = 0.0;
    for (double v : values) {
        var += (v - mean) * (v - mean);
    }
    if (mean_out != nullptr) {
        *mean_out = mean;
    }
    return var / static_cast<double>(values.size() - 1);
}

}  // namespace

TEST(HelixSimDrift, StatisticsForAFixedSeed) {
    DriftConfig config;
    config.q_xy = 0.0125;
    config.q_psi = 3e-4 * config.q_xy / 0.01;
    OdometryDrift drift(config, 42);
    // A robot that stays at the origin while its odometer runs: the estimate
    // then shows the accumulated noise itself.
    const RobotPose origin = makeRobot(0.0, 0.0, 0.0);
    RobotPose previous = drift.advance(origin, 0.0);
    EXPECT_DOUBLE_EQ(previous.x, 0.0);
    EXPECT_DOUBLE_EQ(previous.yaw, 0.0);
    const int n = 20000;
    const double step = 0.5;  // [m] per call
    std::vector<double> dx, dy, dpsi;
    double unwrapped = 0.0;
    for (int k = 1; k <= n; ++k) {
        const RobotPose e = drift.advance(origin, k * step);
        dx.push_back(e.x - previous.x);
        dy.push_back(e.y - previous.y);
        dpsi.push_back(wrapAngle(e.yaw - previous.yaw));
        unwrapped += dpsi.back();
        previous = e;
    }
    double mx = 0.0, my = 0.0, mpsi = 0.0;
    const double vx = variance(dx, &mx);
    const double vy = variance(dy, &my);
    const double vpsi = variance(dpsi, &mpsi);
    // Variance per call = q * step; 20000 samples give about 1 % (1 sigma).
    EXPECT_NEAR(vx, config.q_xy * step, 0.04 * config.q_xy * step);
    EXPECT_NEAR(vy, config.q_xy * step, 0.04 * config.q_xy * step);
    EXPECT_NEAR(vpsi, config.q_psi * step, 0.04 * config.q_psi * step);
    // Zero mean within 4 standard errors.
    EXPECT_LT(std::fabs(mx), 4.0 * std::sqrt(config.q_xy * step / n));
    EXPECT_LT(std::fabs(my), 4.0 * std::sqrt(config.q_xy * step / n));
    EXPECT_LT(std::fabs(mpsi), 4.0 * std::sqrt(config.q_psi * step / n));
    // x and y are not correlated.
    double cov = 0.0;
    for (int k = 0; k < n; ++k) {
        cov += (dx[k] - mx) * (dy[k] - my);
    }
    EXPECT_LT(std::fabs(cov / n) / std::sqrt(vx * vy), 0.03);
    EXPECT_NEAR(drift.distance(), n * step, 1e-6);
    EXPECT_NEAR(wrapAngle(drift.yawError() - unwrapped), 0.0, 1e-9);

    // The same seed gives the same walk; another seed another one.
    OdometryDrift same(config, 42), other(config, 43);
    same.advance(origin, 0.0);
    other.advance(origin, 0.0);
    const RobotPose a = same.advance(origin, 1.0);
    const RobotPose b = other.advance(origin, 1.0);
    OdometryDrift again(config, 42);
    again.advance(origin, 0.0);
    const RobotPose c = again.advance(origin, 1.0);
    EXPECT_EQ(a.x, c.x);
    EXPECT_EQ(a.y, c.y);
    EXPECT_EQ(a.yaw, c.yaw);
    EXPECT_NE(a.x, b.x);

    // The protocol ratio: q_psi = 3e-4 at q_xy = 0.01.
    SimConfig sim = defaultSimConfig();
    sim.drift_q_xy = 0.01;
    EXPECT_NEAR(driftConfigFrom(sim).q_psi, 3e-4, 1e-15);
    sim.drift_q_xy = 0.025;
    EXPECT_NEAR(driftConfigFrom(sim).q_psi, 7.5e-4, 1e-15);
}

TEST(HelixSimDrift, ZeroDriftIsExactAndTurnsAddNoDrift) {
    OdometryDrift none(DriftConfig(), 7);
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> u(-5.0, 5.0);
    double path = 0.0;
    RobotPose last = makeRobot(1.0, -2.0, 0.3);
    for (int k = 0; k < 200; ++k) {
        RobotPose t = makeRobot(u(rng), u(rng), wrapAngle(u(rng)));
        path += std::hypot(t.x - last.x, t.y - last.y);
        last = t;
        const RobotPose e = none.advance(t, path);
        // Bit-exact, not just close.
        EXPECT_EQ(e.x, t.x);
        EXPECT_EQ(e.y, t.y);
        EXPECT_EQ(e.yaw, t.yaw);
        EXPECT_EQ(none.positionError(), 0.0);
    }
    EXPECT_EQ(none.drift().x, 0.0);
    EXPECT_EQ(none.drift().yaw, 0.0);
    EXPECT_EQ(none.distance(), 0.0);

    // With drift: a turn on the spot (no distance) leaves the drift alone, and
    // the estimate is always G applied to the truth.
    DriftConfig config;
    config.q_xy = 0.025;
    config.q_psi = 7.5e-4;
    OdometryDrift drift(config, 11);
    drift.advance(makeRobot(0.0, 0.0, 0.0), 0.0);
    drift.advance(makeRobot(3.0, 0.0, 0.0), 3.0);
    const PlanarTransform g = drift.drift();
    EXPECT_GT(std::hypot(g.x, g.y), 0.0);
    const RobotPose turned = drift.advance(makeRobot(3.0, 0.0, 1.5), 3.0);
    EXPECT_EQ(drift.drift().x, g.x);
    EXPECT_EQ(drift.drift().y, g.y);
    EXPECT_EQ(drift.drift().yaw, g.yaw);
    EXPECT_NEAR(wrapAngle(turned.yaw - (1.5 + g.yaw)), 0.0, 1e-12);
    const Eigen::Vector3d mapped = g.apply(Eigen::Vector3d(3.0, 0.0, 1.2));
    EXPECT_NEAR(turned.x, mapped.x(), 1e-12);
    EXPECT_NEAR(turned.y, mapped.y(), 1e-12);
    EXPECT_NEAR(drift.positionError(), std::hypot(mapped.x() - 3.0, mapped.y()), 1e-12);

    // A yaw drift is a rotation of the estimated frame: driving on moves the
    // position estimate sideways although no new noise is drawn.
    DriftConfig yaw_only;
    yaw_only.q_psi = 0.01;
    OdometryDrift rotating(yaw_only, 5);
    rotating.advance(makeRobot(0.0, 0.0, 0.0), 0.0);
    rotating.advance(makeRobot(1.0, 0.0, 0.0), 1.0);
    const double psi = rotating.drift().yaw;
    ASSERT_GT(std::fabs(psi), 1e-4);
    EXPECT_NEAR(rotating.positionError(), 0.0, 1e-12);  // the yaw error turns about the robot
    rotating.advance(makeRobot(2.0, 0.0, 0.0), 2.0);
    EXPECT_NEAR(rotating.positionError(), 2.0 * std::sin(0.5 * std::fabs(psi)), 1e-9);

    // Loop-closure correction: the position estimate moves by -c.
    const RobotPose before = drift.estimate();
    drift.correct(0.2, -0.1);
    EXPECT_NEAR(drift.estimate().x, before.x - 0.2, 1e-12);
    EXPECT_NEAR(drift.estimate().y, before.y + 0.1, 1e-12);
    EXPECT_NEAR(drift.estimate().yaw, before.yaw, 1e-15);
    EXPECT_EQ(drift.corrections(), 1);
}

TEST(HelixSimDrift, TurnsAddNoiseToTheHeadingOnly) {
    DriftConfig config;
    config.q_turn = 4e-4;
    OdometryDrift drift(config, 21);
    RobotPose previous = drift.advance(makeRobot(1.0, 2.0, 0.0), 0.0);
    const int n = 20000;
    std::vector<double> dpsi;
    for (int k = 1; k <= n; ++k) {
        // Half a radian to the left and back, across the end of the circle too.
        const double turn = k % 2 == 1 ? 0.5 : -0.5;
        const RobotPose e = drift.advance(makeRobot(1.0, 2.0, k % 2 == 1 ? 0.5 : 0.0), 0.0);
        dpsi.push_back(wrapAngle(e.yaw - previous.yaw - turn));
        previous = e;
        ASSERT_NEAR(e.x, 1.0, 1e-9);
        ASSERT_NEAR(e.y, 2.0, 1e-9);
    }
    EXPECT_NEAR(variance(dpsi, nullptr), 0.5 * config.q_turn, 0.04 * 0.5 * config.q_turn);
    // What the back end is told is the covariance of this noise.
    config.q_xy = 0.02;
    config.q_psi = 1e-3;
    const Eigen::Matrix3d step = config.step(2.0, -0.5);
    EXPECT_NEAR(step(0, 0), 0.04, 1e-15);
    EXPECT_NEAR(step(1, 1), 0.04, 1e-15);
    EXPECT_NEAR(step(2, 2), 2e-3 + 2e-4, 1e-15);
    EXPECT_EQ(step(0, 2), 0.0);
}

// A vehicle drifts a little while it turns on the spot. Its turns count as no
// way, so the path of a frame can be shorter than that of the frame before.
TEST(HelixSimDrift, AStepBackOfThePathAddsNoNoise) {
    DriftConfig config;
    config.q_xy = 3e-4;
    config.q_psi = 2.5e-5;
    config.q_turn = 6.6e-5;
    EXPECT_TRUE(config.step(-0.2, 0.3).isApprox(config.step(0.0, 0.3)));
    EXPECT_GE(config.step(-0.2, 0.0).diagonal().minCoeff(), 0.0);
}

TEST(HelixSimDrift, ConstantErrorsGrowWithTheWayAndLeaveTheNoiseAlone) {
    DriftConfig noise, constant, both;
    noise.q_xy = both.q_xy = 3e-4;
    noise.q_psi = both.q_psi = 2.5e-5;
    constant.bias_scale = both.bias_scale = 0.01;
    constant.bias_psi = both.bias_psi = 8.7e-4;
    double scale = 0.0, turn = 0.0;
    const int seeds = 4000;
    for (int seed = 0; seed < seeds; ++seed) {
        OdometryDrift a(noise, seed), b(constant, seed), c(both, seed);
        RobotPose p;
        for (OdometryDrift* d : {&a, &b, &c}) {
            d->advance(p, 0.0);
        }
        for (int i = 1; i <= 20; ++i) {
            p.x = 0.5 * i;
            for (OdometryDrift* d : {&a, &b, &c}) {
                d->advance(p, 0.5 * i);
            }
            // The heading has both errors, one on top of the other.
            EXPECT_NEAR(c.drift().yaw, a.drift().yaw + b.drift().yaw, 1e-12);
        }
        scale += std::pow(b.estimate().x / 10.0 - 1.0, 2) / seeds;
        turn += std::pow(b.yawError() / 10.0, 2) / seeds;
        // On a straight line the constant errors bend the way into an arc, d and h after 10 m.
        const double k = b.yawError() / 10.0, s = b.estimate().x;
        EXPECT_NEAR(b.estimate().y, 0.5 * k * s * 10.0, 0.06 * std::fabs(k) * 100.0 + 1e-6);
    }
    EXPECT_NEAR(std::sqrt(scale), 0.01, 5e-4);
    EXPECT_NEAR(std::sqrt(turn), 8.7e-4, 4e-5);
}

TEST(HelixSimDrift, LandmarkFrameConversionRoundTrip) {
    std::mt19937 rng(9);
    std::uniform_real_distribution<double> u(-3.0, 3.0);
    for (int trial = 0; trial < 50; ++trial) {
        PlanarTransform g;
        g.x = 0.3 * u(rng);
        g.y = 0.3 * u(rng);
        g.yaw = 0.1 * u(rng);
        hesfm::HelixLandmark in_estimated;
        in_estimated.id = 7;
        in_estimated.position = Eigen::Vector3d(u(rng), u(rng), 0.5 + 0.1 * u(rng));
        Eigen::Matrix3d a;
        a << u(rng), u(rng), u(rng), u(rng), u(rng), u(rng), u(rng), u(rng), u(rng);
        in_estimated.position_cov = a * a.transpose() + 0.01 * Eigen::Matrix3d::Identity();
        in_estimated.class_id = 4;
        in_estimated.confirmed = true;

        const hesfm::HelixLandmark in_true = landmarkToTrueFrame(in_estimated, g);
        // Back with the drift itself.
        EXPECT_LT((g.apply(in_true.position) - in_estimated.position).norm(), 1e-12);
        const Eigen::Matrix3d r = g.rotation();
        EXPECT_LT((r * in_true.position_cov * r.transpose() - in_estimated.position_cov).norm(),
                  1e-10);
        // The rest of the record is untouched; z and its variance too.
        EXPECT_EQ(in_true.id, 7u);
        EXPECT_EQ(in_true.class_id, 4);
        EXPECT_TRUE(in_true.confirmed);
        EXPECT_DOUBLE_EQ(in_true.position.z(), in_estimated.position.z());
        EXPECT_NEAR(in_true.position_cov(2, 2), in_estimated.position_cov(2, 2), 1e-12);
        EXPECT_NEAR(in_true.position_cov.trace(), in_estimated.position_cov.trace(), 1e-10);

        // The landmark sits at the same place relative to the robot in both
        // frames: this is what the conversion is for.
        const RobotPose truth = makeRobot(u(rng), u(rng), u(rng));
        const Eigen::Vector3d est_xy = g.apply(Eigen::Vector3d(truth.x, truth.y, 0.0));
        const double est_yaw = truth.yaw + g.yaw;
        auto relative = [](const Eigen::Vector3d& p, double x, double y, double yaw) {
            const double dx = p.x() - x, dy = p.y() - y;
            return Eigen::Vector2d(std::cos(yaw) * dx + std::sin(yaw) * dy,
                                   -std::sin(yaw) * dx + std::cos(yaw) * dy);
        };
        EXPECT_LT((relative(in_true.position, truth.x, truth.y, truth.yaw) -
                   relative(in_estimated.position, est_xy.x(), est_xy.y(), est_yaw))
                      .norm(),
                  1e-12);
        // applyInverse undoes apply.
        const Eigen::Vector3d p(u(rng), u(rng), u(rng));
        EXPECT_LT((g.applyInverse(g.apply(p)) - p).norm(), 1e-12);
        EXPECT_LT((g.isometry() * p - g.apply(p)).norm(), 1e-12);
    }
    // No drift: the identity.
    hesfm::HelixLandmark lm;
    lm.position = Eigen::Vector3d(1.0, 2.0, 3.0);
    const hesfm::HelixLandmark same = landmarkToTrueFrame(lm, PlanarTransform());
    EXPECT_EQ(same.position, lm.position);
    EXPECT_EQ(same.position_cov, lm.position_cov);
}

TEST(HelixSimLayers, ObjectLayerConfigFollowsTheProtocol) {
    SimConfig config = protocolSimConfig();
    ObjectLayerConfig objects;
    std::string error;
    ASSERT_TRUE(loadObjectLayerConfig(config, objects, &error)) << error;
    EXPECT_TRUE(objects.enabled);
    EXPECT_EQ(objects.detector.num_classes, 37);
    EXPECT_EQ(objects.detector.object_classes, protocolObjectClasses());
    EXPECT_EQ(objects.detector.cuboid_classes, protocolObjectClasses());
    EXPECT_EQ(objects.detector.structural_classes, (std::vector<int>{0, 1, 21}));
    EXPECT_EQ(objects.detector.merge_groups, (std::vector<std::vector<int>>{{6, 13}}));
    EXPECT_EQ(objects.map.merge_groups, objects.detector.merge_groups);
    EXPECT_EQ(objects.map.loop_closure_mode, hesfm::HelixLoopClosureMode::CORRECT_ROBOT);
    // Only a loop closure corrects the robot (the threshold of the LC flag).
    EXPECT_DOUBLE_EQ(objects.map.correct_robot_min_drift_var, 0.25);
    EXPECT_DOUBLE_EQ(objects.map.correct_robot_min_drift_var,
                     objects.map.loop_closure_drift_var);
    // The filter's growth model is the simulated drift, planar, distance only.
    EXPECT_DOUBLE_EQ(objects.map.q_xy, 0.0125);
    EXPECT_NEAR(objects.map.q_psi_s, 3.75e-4, 1e-15);
    EXPECT_DOUBLE_EQ(objects.map.q_z, 0.0);
    EXPECT_DOUBLE_EQ(objects.map.q_psi_r, 0.0);
    // Everything else is the file of the live node.
    EXPECT_EQ(objects.detector.min_points, 30);
    EXPECT_DOUBLE_EQ(objects.detector.cluster_voxel, 0.1);
    EXPECT_DOUBLE_EQ(objects.detector.kappa_p, 0.25);
    EXPECT_DOUBLE_EQ(objects.map.chi2_gate, 11.34);
    EXPECT_EQ(objects.map.min_observations, 2);
    EXPECT_DOUBLE_EQ(objects.map.loop_closure_drift_var, 0.25);
    EXPECT_DOUBLE_EQ(objects.view_max_range, 3.0);

    // Every protocol level; the floors hold when the drift is zero.
    config.drift_q_xy = 0.025;
    ASSERT_TRUE(loadObjectLayerConfig(config, objects, &error)) << error;
    EXPECT_DOUBLE_EQ(objects.map.q_xy, 0.025);
    EXPECT_NEAR(objects.map.q_psi_s, 7.5e-4, 1e-15);
    config.drift_q_xy = 0.0;
    ASSERT_TRUE(loadObjectLayerConfig(config, objects, &error)) << error;
    EXPECT_DOUBLE_EQ(objects.map.q_xy, 1e-4);
    EXPECT_DOUBLE_EQ(objects.map.q_psi_s, 3e-6);
    // No drift: the estimate is the truth and is never corrected.
    EXPECT_EQ(objects.map.loop_closure_mode, hesfm::HelixLoopClosureMode::MOVE_LANDMARK);

    // Overrides are applied in order; a typo or a bad value is an error.
    config.objects_overrides.emplace_back("loop_closure_mode", "move_landmark");
    config.objects_overrides.emplace_back("correct_robot_min_drift_var", "0.1");
    config.objects_enabled = false;
    ASSERT_TRUE(loadObjectLayerConfig(config, objects, &error)) << error;
    EXPECT_FALSE(objects.enabled);
    EXPECT_EQ(objects.map.loop_closure_mode, hesfm::HelixLoopClosureMode::MOVE_LANDMARK);
    EXPECT_DOUBLE_EQ(objects.map.correct_robot_min_drift_var, 0.1);
    config.objects_overrides.emplace_back("min_pionts", "3");
    EXPECT_FALSE(loadObjectLayerConfig(config, objects, &error));
    EXPECT_NE(error.find("min_pionts"), std::string::npos);
    config.objects_overrides.back() = {"loop_closure_mode", "sideways"};
    EXPECT_FALSE(loadObjectLayerConfig(config, objects, &error));
    config.objects_overrides.back() = {"min_points", "many"};
    EXPECT_FALSE(loadObjectLayerConfig(config, objects, &error));

    // The built-in protocol (no file on disk) gives the same class table.
    const SimConfig built_in = defaultSimConfig();
    ASSERT_TRUE(loadObjectLayerConfig(built_in, objects, &error)) << error;
    EXPECT_EQ(objects.detector.object_classes, protocolObjectClasses());
    EXPECT_EQ(objects.map.loop_closure_mode, hesfm::HelixLoopClosureMode::CORRECT_ROBOT);

    LayersConfig layers;
    ASSERT_TRUE(layersConfigFrom(protocolSimConfig(), layers, &error)) << error;
    EXPECT_DOUBLE_EQ(layers.free_space_resolution, 0.1);
    EXPECT_DOUBLE_EQ(layers.free_space_max_range, 4.5);
    EXPECT_DOUBLE_EQ(layers.drift.q_xy, 0.0125);
}

TEST(HelixSimLayers, FreeSpaceComesFromTheRenderedFramesOnly) {
    const ExecutorFixture fx;
    ExecutorConfig exec;
    exec.wall_clock_cap_s = 0.0;
    exec.budget_steps = 4;
    ScriptedPolicy policy;  // never offers a goal: four quarter turns on the spot
    exec.max_fallbacks = 10;
    SimLayers layers(testLayersConfig(0.0), 5, &fx.room);
    const ExecutorRun run = runExecutor(fx, exec, policy, makeRobot(0.0, 0.0, 0.0), 1, 2, nullptr,
                                        nullptr, &layers);
    ASSERT_EQ(run.stats.frames, 5);
    const hesfm::HelixOccupancy& occ = layers.occupancy();
    EXPECT_GT(occ.size(), 1000u);
    EXPECT_EQ(layers.stats().free_space_voxels, occ.size());
    // Air in front of the camera is free, the walls are occupied, and what is
    // behind a wall was never seen.
    EXPECT_TRUE(occ.isFree(Eigen::Vector3d(1.0, 0.0, 1.0)));
    EXPECT_TRUE(occ.isFree(Eigen::Vector3d(0.0, -1.0, 0.8)));
    EXPECT_TRUE(occ.isOccupied(Eigen::Vector3d(2.03, 0.0, 1.0)));
    EXPECT_TRUE(occ.isOccupied(Eigen::Vector3d(0.0, 1.53, 0.9)));
    EXPECT_TRUE(occ.isUnknown(Eigen::Vector3d(2.4, 0.0, 1.0)));
    EXPECT_TRUE(occ.isUnknown(Eigen::Vector3d(0.0, 0.0, 3.0)));
    // The camera looks down 20 deg and sees 29 deg up from the boresight:
    // nothing straight above the robot was carved.
    EXPECT_TRUE(occ.isUnknown(Eigen::Vector3d(0.0, 0.0, 2.2)));

    // The policy got the layer through PolicyInput::extra, and no landmark.
    ASSERT_EQ(policy.inputs.size(), 4u);
    const PlannerLayers* given = static_cast<const PlannerLayers*>(policy.inputs[0].extra);
    ASSERT_NE(given, nullptr);
    EXPECT_EQ(given, &layers.plannerLayers());
    EXPECT_EQ(given->occupancy, &occ);
    EXPECT_TRUE(given->object_layer);
    EXPECT_TRUE(given->landmarks.empty());  // an empty room has no object

    // Zero drift: the estimate is the truth, in every frame.
    EXPECT_EQ(layers.stats().frames, 5);
    EXPECT_EQ(layers.stats().ate(), 0.0);
    EXPECT_EQ(layers.stats().final_position_error, 0.0);
    EXPECT_EQ(layers.stats().robot_corrections, 0);
    // Frontier diagnostics of the last planning step. The robot only turned
    // in a closed room: most frontier voxels of the flight band are above the
    // sensor height, on the top faces of the view frustums (the camera sees
    // only 9 deg above the horizon).
    EXPECT_GT(layers.stats().frontier_voxels, 100u);
    EXPECT_LT(layers.stats().frontier_voxels_below, layers.stats().frontier_voxels / 4);
    // The cycle log carries the layers, before the volatile part.
    ASSERT_EQ(run.cycles.size(), 4u);
    EXPECT_NE(run.cycles[3].find("\"layers\": {\"free_space_voxels\": " +
                                 std::to_string(occ.size())),
              std::string::npos);
    EXPECT_NE(run.cycles[3].find("\"ate\": 0.000000"), std::string::npos);
    EXPECT_EQ(run.cycles[3].find("\"policy\""), std::string::npos);  // nothing to say
    JsonValue parsed;
    std::string error;
    ASSERT_TRUE(parseJson(layers.resultJson(), parsed, &error)) << error;
    ASSERT_TRUE(parseJson(layers.timingJson(), parsed, &error)) << error;
}

TEST(HelixSimLayers, DriftMovesTheEstimateNotTheMap) {
    const ObjectRoomFixture fx;
    ExecutorConfig exec;
    exec.wall_clock_cap_s = 0.0;
    exec.budget_steps = 8;
    const std::vector<std::vector<Goal>> script = {
        {makeGoal(-1.0, 0.5, 0.0)},  {makeGoal(-1.0, -0.5, 0.0)}, {makeGoal(-0.2, -0.6, 0.3)},
        {makeGoal(-0.2, 0.6, -0.3)}, {makeGoal(-1.2, 0.0, 0.0)},  {makeGoal(0.3, 0.6, -0.5)},
        {makeGoal(0.3, -0.6, 0.5)},  {makeGoal(-1.0, 0.0, 0.0)}};
    const RobotPose start = makeRobot(-0.5, 0.0, 0.0);

    struct LayerRun {
        ExecutorRun run;
        CountingObserver observer;
        LayerStats stats;
        std::string json;
        hesfm::HelixLandmarkList in_true, in_estimated;
        PlanarTransform drift;
        LandmarkScore score;
        LandmarkAssignment one_to_one;
        std::vector<int> seen;
    };
    auto runWith = [&](double q_xy, uint64_t drift_seed) {
        LayerRun out;
        ScriptedPolicy policy;
        policy.script = script;
        SimLayers layers(testLayersConfig(q_xy, true), drift_seed, &fx.room);
        out.run = runExecutor(fx, exec, policy, start, 1, 2, &out.observer, nullptr, &layers);
        out.stats = layers.stats();
        out.json = layers.resultJson();
        out.in_true = layers.landmarksInTrueFrame();
        out.in_estimated = layers.objectMap().landmarks();
        out.drift = layers.drift().drift();
        out.score = layers.scoreLandmarks(true);
        out.one_to_one = layers.assignLandmarksToInstances();
        out.seen = layers.seenInstances();
        return out;
    };
    const LayerRun ra = runWith(0.0, 21);
    const LayerRun rb = runWith(0.025, 21);
    const LayerRun rc = runWith(0.025, 21);
    const ExecutorRun& a = ra.run;
    const ExecutorRun& b = rb.run;
    const ExecutorRun& c = rc.run;
    const CountingObserver& seen_exact = ra.observer;
    const CountingObserver& seen_drift = rb.observer;
    const LayerStats& exact = ra.stats;
    const LayerStats& drifting = rb.stats;
    const std::string& json_exact = ra.json;
    const std::string& json_drift = rb.json;
    const std::string& json_again = rc.json;
    const hesfm::HelixLandmarkList& lm_exact = ra.in_true;
    const hesfm::HelixLandmarkList& lm_drift = rb.in_true;
    const hesfm::HelixLandmarkList& est_exact = ra.in_estimated;
    const hesfm::HelixLandmarkList& est_drift = rb.in_estimated;
    const PlanarTransform& g_exact = ra.drift;
    const PlanarTransform& g_drift = rb.drift;

    // The dense map, the coverage and the motion do not depend on the drift:
    // they use the true pose.
    EXPECT_EQ(a.steps, b.steps);
    EXPECT_EQ(resultJson(a.result), resultJson(b.result));
    EXPECT_EQ(executorStatsJson(a.stats), executorStatsJson(b.stats));
    EXPECT_GT(a.stats.path_length, 5.0);

    // The estimate does.
    EXPECT_TRUE(seen_exact.estimate_is_truth);
    EXPECT_FALSE(seen_drift.estimate_is_truth);
    EXPECT_EQ(exact.ate(), 0.0);
    EXPECT_GT(drifting.ate(), 0.01);
    EXPECT_GT(drifting.max_position_error, drifting.ate());
    EXPECT_EQ(g_exact.x, 0.0);
    EXPECT_NE(g_drift.x, 0.0);

    // The object layer found the box, as a chair, where it is.
    ASSERT_GE(lm_exact.size(), 1u);
    const Eigen::Vector3d centre = (0.5f * (fx.box_lo + fx.box_hi)).cast<double>();
    bool found = false;
    for (const hesfm::HelixLandmark& lm : lm_exact) {
        EXPECT_TRUE(lm.confirmed);
        if (lm.class_id == 4 && (lm.position - centre).norm() < 0.45) {
            found = true;
        }
    }
    EXPECT_TRUE(found);
    EXPECT_GT(exact.associations, 3);
    EXPECT_GT(exact.object_points, 100);
    EXPECT_EQ(exact.landmarks_confirmed, static_cast<int>(lm_exact.size()));
    EXPECT_GE(ra.score.matched, 1);
    EXPECT_LT(ra.score.mean_error, 0.45);
    EXPECT_EQ(ra.score.landmarks, static_cast<int>(lm_exact.size()));
    JsonValue parsed;
    std::string json_error;
    ASSERT_TRUE(parseJson(json_exact, parsed, &json_error)) << json_error;
    EXPECT_EQ(parsed.find("objects")->find("landmark_error")->find("matched")->number,
              static_cast<double>(ra.score.matched));
    EXPECT_EQ(parsed.find("drift")->find("ate")->number, 0.0);
    // One to one: the box is the only object instance of the room (the walls,
    // floor and ceiling are sensed instances too, but structural), so at most
    // one landmark can be paired, within 0.5 m.
    EXPECT_NE(std::find(ra.seen.begin(), ra.seen.end(), 50), ra.seen.end());
    EXPECT_GT(ra.seen.size(), 1u);
    EXPECT_TRUE(std::is_sorted(ra.seen.begin(), ra.seen.end()));
    EXPECT_EQ(ra.one_to_one.instances_seen, 1);
    EXPECT_EQ(ra.one_to_one.landmarks, static_cast<int>(lm_exact.size()));
    EXPECT_EQ(ra.one_to_one.matched, 1);
    EXPECT_LT(ra.one_to_one.mean_error, 0.45);
    EXPECT_DOUBLE_EQ(ra.one_to_one.gate, 0.5);
    const JsonValue* assignment = parsed.find("objects")->find("landmark_assignment");
    ASSERT_NE(assignment, nullptr);
    EXPECT_EQ(assignment->find("instances_seen")->number, 1.0);
    EXPECT_EQ(assignment->find("matched_one_to_one")->number, 1.0);
    EXPECT_NEAR(assignment->find("mean_error_one_to_one")->number, ra.one_to_one.mean_error,
                1e-6);
    // The drift at matched path lengths: zero without drift.
    const JsonValue* at_m = parsed.find("drift")->find("error_at_m");
    ASSERT_NE(at_m, nullptr);
    EXPECT_EQ(at_m->find("5")->number, 0.0);
    // Without drift the two frames are one frame.
    ASSERT_EQ(lm_exact.size(), est_exact.size());
    EXPECT_EQ(lm_exact[0].position, est_exact[0].position);

    // With drift the landmarks handed to a planner are the estimated-frame
    // ones mapped with the inverse of the current drift.
    ASSERT_GE(lm_drift.size(), 1u);
    ASSERT_EQ(lm_drift.size(), est_drift.size());
    for (std::size_t i = 0; i < lm_drift.size(); ++i) {
        EXPECT_LT((g_drift.apply(lm_drift[i].position) - est_drift[i].position).norm(), 1e-12);
        EXPECT_EQ(lm_drift[i].id, est_drift[i].id);
    }
    // The map's growth model saw the estimated motion: a landmark's published
    // variance grew between sightings, and re-observations corrected the pose.
    EXPECT_GT(drifting.max_published_variance_ever, exact.max_published_variance_ever);
    EXPECT_GT(drifting.robot_corrections, 0);
    EXPECT_GT(drifting.correction_sum, 0.0);

    // Same seeds: the same bytes, layers included.
    EXPECT_EQ(b.cycles, c.cycles);
    EXPECT_EQ(json_drift, json_again);
    EXPECT_NE(json_drift, json_exact);
}

// Amendment A11: the position error of the estimate at matched path lengths
// (the first frame that reaches 5, 10, 20 m), so that methods are compared
// at equal distance, not over episodes of different length.
TEST(HelixSimLayers, PositionErrorAtMatchedPathLengths) {
    LayersConfig config = testLayersConfig(0.0125);
    config.objects.enabled = false;
    EXPECT_EQ(config.drift_report_lengths, (std::vector<double>{5.0, 10.0, 20.0}));
    SimLayers layers(config, 7, nullptr);
    // Frames without geometry along a straight line; 4.9999999 m is 5 m up to
    // the rounding of a budget cut.
    const std::vector<double> path = {0.0, 2.5, 4.9999999, 5.3, 7.0, 9.6, 10.0, 12.5};
    std::vector<double> errors;
    for (std::size_t i = 0; i < path.size(); ++i) {
        FrameObservation obs;
        const RobotPose truth = makeRobot(path[i], 0.0, 0.0);
        obs.body_pose = makeBodyPose(truth.x, truth.y, truth.z, truth.yaw);
        obs.origin = obs.body_pose.translation();
        obs.estimated_body_pose = layers.estimate(truth, path[i]);
        obs.path_length = path[i];
        obs.sim_time = static_cast<double>(i);
        layers.onFrame(obs);
        errors.push_back(layers.drift().positionError());
    }
    ASSERT_EQ(layers.stats().error_at_length.size(), 3u);
    EXPECT_GT(errors[2], 0.0);
    EXPECT_DOUBLE_EQ(layers.stats().error_at_length[0], errors[2]);
    EXPECT_DOUBLE_EQ(layers.stats().error_at_length[1], errors[6]);
    EXPECT_TRUE(std::isnan(layers.stats().error_at_length[2]));  // 20 m never reached
    EXPECT_NE(errors[2], errors[3]);  // the first frame counts, not a later one
    JsonValue parsed;
    std::string error;
    ASSERT_TRUE(parseJson(layers.resultJson(), parsed, &error)) << error;
    const JsonValue* at_m = parsed.find("drift")->find("error_at_m");
    ASSERT_NE(at_m, nullptr);
    EXPECT_NEAR(at_m->find("5")->number, errors[2], 1e-6);
    EXPECT_NEAR(at_m->find("10")->number, errors[6], 1e-6);
    ASSERT_NE(at_m->find("20"), nullptr);
    EXPECT_TRUE(at_m->find("20")->isNull());
    // ATE is kept as it was.
    EXPECT_GT(parsed.find("drift")->find("ate")->number, 0.0);
}

// Amendment A11: one landmark per instance at most. The assignment has the
// most allowed pairs (same class or merge group, within the gate) and, among
// those, the smallest summed distance (the library's Kuhn-Munkres solver).
TEST(HelixSimLayers, LandmarksAreAssignedOneToOne) {
    using V = Eigen::Vector3d;
    const auto any = [](int, int) { return true; };
    // Two landmarks near one instance: one pair, the nearer landmark.
    EXPECT_EQ(assignLandmarks({V(0.1, 0, 0), V(0.3, 0, 0)}, {V(0, 0, 0)}, 0.5, any),
              (std::vector<int>{0, -1}));
    // Nearest first would pair L1 with A and leave L2 out (B is beyond the
    // gate for L2); the assignment pairs both.
    EXPECT_EQ(assignLandmarks({V(0.3, 0, 0), V(0.05, 0, 0)}, {V(0, 0, 0), V(0.6, 0, 0)}, 0.5,
                              any),
              (std::vector<int>{1, 0}));
    // The most pairs first: L1-A + L2-B (0.55 in all) beats L2-A alone (0.35).
    EXPECT_EQ(assignLandmarks({V(0, 0, 0), V(0.45, 0, 0)}, {V(0.1, 0, 0), V(0.9, 0, 0)}, 0.5,
                              any),
              (std::vector<int>{0, 1}));
    // The class rule and the gate.
    EXPECT_EQ(assignLandmarks({V(0, 0, 0)}, {V(0.01, 0, 0)}, 0.5,
                              [](int, int) { return false; }),
              (std::vector<int>{-1}));
    EXPECT_EQ(assignLandmarks({V(0, 0, 0)}, {V(0.51, 0, 0)}, 0.5, any), (std::vector<int>{-1}));
    EXPECT_EQ(assignLandmarks({V(0, 0, 0)}, {V(0.49, 0, 0)}, 0.5, any), (std::vector<int>{0}));
    // Only the allowed instance of two: the class decides, not the distance.
    EXPECT_EQ(assignLandmarks({V(0, 0, 0)}, {V(0.05, 0, 0), V(0.3, 0, 0)}, 0.5,
                              [](int, int j) { return j == 1; }),
              (std::vector<int>{1}));
    // Empty sides; more landmarks than instances.
    EXPECT_TRUE(assignLandmarks({}, {V(0, 0, 0)}, 0.5, any).empty());
    EXPECT_EQ(assignLandmarks({V(0, 0, 0)}, {}, 0.5, any), (std::vector<int>{-1}));
    const std::vector<int> three = assignLandmarks(
        {V(0, 0, 0), V(0.1, 0, 0), V(0.2, 0, 0)}, {V(0.05, 0, 0), V(0.15, 0, 0)}, 0.5, any);
    EXPECT_EQ(std::count(three.begin(), three.end(), -1), 1);
    EXPECT_EQ(std::count(three.begin(), three.end(), 0), 1);
    EXPECT_EQ(std::count(three.begin(), three.end(), 1), 1);
}

// A pixel without a depth return integrates nothing into the free-space layer
// (the protocol); with carve_no_return its ray is carved free out to the
// camera range, beyond anything the camera measured.
TEST(HelixSimLayers, PixelsWithoutAReturnCarveNothingUnlessAsked) {
    // An open scene: one box 2 m in front of the camera and nothing else.
    Scene open;
    open.name = "open";
    addBox(open, Eigen::Vector3f(2.0f, -0.4f, 0.0f), Eigen::Vector3f(2.4f, 0.4f, 1.6f), 4, 1);
    Bvh bvh;
    bvh.build(open.vertices, open.faces);
    SimConfig config = protocolSimConfig();
    EXPECT_FALSE(config.free_space_carve_no_return);  // the protocol
    config.objects_enabled = false;
    const Renderer renderer(open, bvh, config.camera);
    RenderOptions options;
    options.noise = config.noise;
    options.key.seed = 3;
    options.max_trace_range = config.camera.range_max;
    RenderedFrame frame;
    renderer.render(makeBodyPose(0.0, 0.0, 1.2, 0.0), options, frame);
    ASSERT_GT(frame.returns.size(), 500u);
    ASSERT_GT(frame.free_rays.size(), 5000u);
    OracleModel model(0.1);
    MapperFrame mapper_frame;
    buildMapperFrame(frame, model, &open, 0, 0.0, mapper_frame);
    FrameObservation obs;
    buildFrameObservation(frame, mapper_frame, config.camera, obs);

    std::string error;
    LayersConfig protocol_config;
    ASSERT_TRUE(layersConfigFrom(config, protocol_config, &error)) << error;
    EXPECT_FALSE(protocol_config.carve_no_return);
    config.free_space_carve_no_return = true;
    LayersConfig carving_config;
    ASSERT_TRUE(layersConfigFrom(config, carving_config, &error)) << error;
    EXPECT_TRUE(carving_config.carve_no_return);
    EXPECT_TRUE(LayersConfig().carve_no_return);  // the struct default is the old behaviour

    SimLayers protocol(protocol_config, 1, &open);
    SimLayers carving(carving_config, 1, &open);
    protocol.onFrame(obs);
    carving.onFrame(obs);
    const hesfm::HelixOccupancy& occ = protocol.occupancy();
    const hesfm::HelixOccupancy& carved = carving.occupancy();

    // Protocol: the known voxels are exactly the voxels on the rays from the
    // sensor to the returns. Nothing else was touched.
    std::set<hesfm::HelixOccupancy::Key> on_return_rays;
    double farthest = 0.0;
    for (const Eigen::Vector3f& p : obs.returns) {
        const Eigen::Vector3d hit = p.cast<double>();
        farthest = std::max(farthest, (hit - obs.origin).norm());
        hesfm::helixTraverseVoxels(obs.origin, hit, 0.1,
                                   [&](const hesfm::HelixOccupancy::Key& key, double) {
                                       on_return_rays.insert(key);
                                       return true;
                                   });
    }
    ASSERT_LT(farthest, 3.0);  // the box, not the camera range
    EXPECT_EQ(occ.size(), on_return_rays.size());
    std::size_t free_voxels = 0;
    std::size_t occupied = 0;
    for (const auto& voxel : occ.voxels()) {
        ASSERT_EQ(on_return_rays.count(voxel.first), 1u);
        const double range = (occ.centerOf(voxel.first) - obs.origin).norm();
        if (occ.isFree(voxel.first)) {
            ++free_voxels;
            // No free voxel beyond the hits.
            ASSERT_LT(range, farthest + 0.1 * std::sqrt(3.0));
        } else {
            ++occupied;
        }
    }
    EXPECT_GT(free_voxels, 500u);
    EXPECT_GT(occupied, 50u);

    // In front of the box: free in both. The box face: occupied in both.
    EXPECT_TRUE(occ.isFree(Eigen::Vector3d(1.05, 0.05, 1.05)));
    EXPECT_TRUE(carved.isFree(Eigen::Vector3d(1.05, 0.05, 1.05)));
    EXPECT_TRUE(occ.isOccupied(Eigen::Vector3d(2.05, 0.05, 1.05)));
    EXPECT_TRUE(carved.isOccupied(Eigen::Vector3d(2.05, 0.05, 1.05)));
    // Beside and behind the box, inside the view frustum, where no ray
    // returned: unknown in the protocol, carved free with the switch on.
    for (const Eigen::Vector3d& p : {Eigen::Vector3d(3.05, 1.55, 1.05),
                                     Eigen::Vector3d(4.05, -1.05, 0.55),
                                     Eigen::Vector3d(1.55, 1.05, 0.25)}) {
        EXPECT_TRUE(occ.isUnknown(p)) << p.transpose();
        EXPECT_TRUE(carved.isFree(p)) << p.transpose();
    }
    // Carving adds free voxels out to the camera range and removes nothing.
    EXPECT_GT(carved.size(), 5 * occ.size());
    double carved_farthest = 0.0;
    std::size_t carved_occupied = 0;
    for (const auto& voxel : carved.voxels()) {
        carved_occupied += carved.isOccupied(voxel.first) ? 1U : 0U;
        if (carved.isFree(voxel.first)) {
            carved_farthest = std::max(carved_farthest,
                                       (carved.centerOf(voxel.first) - obs.origin).norm());
        }
    }
    EXPECT_GT(carved_farthest, 4.3);
    EXPECT_EQ(carved_occupied, occupied);
    for (const auto& voxel : occ.voxels()) {
        ASSERT_EQ(carved.state(voxel.first), occ.state(voxel.first));
    }

    // The result records the setting.
    JsonValue parsed;
    ASSERT_TRUE(parseJson(protocol.resultJson(), parsed, &error)) << error;
    EXPECT_FALSE(parsed.find("free_space")->find("carve_no_return")->boolean);
    EXPECT_EQ(parsed.find("free_space")->find("voxels")->number, static_cast<double>(occ.size()));
    ASSERT_TRUE(parseJson(carving.resultJson(), parsed, &error)) << error;
    EXPECT_TRUE(parsed.find("free_space")->find("carve_no_return")->boolean);
}

// Amendment A8. A pixel without a return is either (a) a ray that leaves the
// mesh or (b) a ray whose first surface lies beyond the camera range. Traced
// without a range limit, the renderer tells them apart; (b) is a max-range
// ray and carves free space out to the camera range (as the library and the
// live node do), (a) carves nothing. The mapper input does not change.
TEST(HelixSimLayers, MaxRangeRaysCarveToTheRangeAndRaysLeavingTheMeshCarveNothing) {
    // A box 2 m ahead, a wall 6 m ahead on the left half, nothing else.
    Scene open;
    open.name = "open";
    addBox(open, Eigen::Vector3f(2.0f, -0.4f, 0.0f), Eigen::Vector3f(2.4f, 0.4f, 1.6f), 4, 1);
    addBox(open, Eigen::Vector3f(6.0f, 0.8f, 0.0f), Eigen::Vector3f(6.2f, 5.0f, 3.0f), 0, 2);
    Bvh bvh;
    bvh.build(open.vertices, open.faces);
    SimConfig config = protocolSimConfig();
    EXPECT_TRUE(config.free_space_carve_max_range);  // the protocol
    EXPECT_FALSE(config.free_space_carve_no_return);
    config.objects_enabled = false;
    const Renderer renderer(open, bvh, config.camera);
    const Eigen::Isometry3d pose = makeBodyPose(0.0, 0.0, 1.2, 0.0);
    RenderOptions options;
    options.noise = config.noise;
    options.key.seed = 3;
    RenderedFrame far, near;
    options.max_trace_range = std::numeric_limits<double>::infinity();
    renderer.render(pose, options, far);
    options.max_trace_range = config.camera.range_max;
    renderer.render(pose, options, near);

    // ---- the renderer ----
    EXPECT_TRUE(far.traced_beyond_range);
    EXPECT_FALSE(near.traced_beyond_range);
    EXPECT_TRUE(near.beyond_range_rays.empty());
    ASSERT_GT(far.beyond_range_rays.size(), 500u);
    // Inside the range nothing changes: returns, points, statuses, labels.
    EXPECT_EQ(far.returns, near.returns);
    EXPECT_EQ(far.free_rays, near.free_rays);
    EXPECT_EQ(far.status, near.status);
    EXPECT_EQ(far.in_range, near.in_range);
    EXPECT_EQ(far.num_in_range, near.num_in_range);
    for (int32_t p : far.returns) {
        ASSERT_EQ(far.point_noisy[p], near.point_noisy[p]);
        ASSERT_EQ(far.label[p], near.label[p]);
        ASSERT_EQ(far.instance[p], near.instance[p]);
    }
    // (b) are free rays whose surface is the far wall, beyond the range; the
    // other free rays hit nothing at all.
    std::set<int32_t> beyond(far.beyond_range_rays.begin(), far.beyond_range_rays.end());
    std::size_t no_hit = 0;
    for (int32_t p : far.free_rays) {
        EXPECT_EQ(far.status[p], PixelStatus::NO_RETURN);
        if (beyond.count(p) > 0) {
            ASSERT_GT(far.range_true[p], 4.5f);
            ASSERT_TRUE(std::isfinite(far.range_true[p]));
            ASSERT_EQ(far.instance[p], 2);
        } else {
            ++no_hit;
            ASSERT_FALSE(std::isfinite(far.range_true[p]));
            ASSERT_EQ(far.triangle[p], -1);
        }
        ASSERT_FALSE(std::isfinite(near.range_true[p]));  // traced to the range: no hit
    }
    ASSERT_GT(no_hit, 5000u);
    EXPECT_EQ(no_hit + beyond.size(), far.free_rays.size());

    // ---- the free-space layer ----
    OracleModel model(0.1);
    MapperFrame mapper_frame;
    buildMapperFrame(far, model, &open, 0, 0.0, mapper_frame);
    FrameObservation obs;
    buildFrameObservation(far, mapper_frame, config.camera, obs);
    EXPECT_TRUE(obs.beyond_range_known);
    ASSERT_EQ(obs.beyond_range_directions.size(), beyond.size());
    std::string error;
    LayersConfig carving_config, plain_config;
    ASSERT_TRUE(layersConfigFrom(config, carving_config, &error)) << error;
    EXPECT_TRUE(carving_config.carve_max_range);
    EXPECT_FALSE(LayersConfig().carve_max_range);  // the struct default: as before
    config.free_space_carve_max_range = false;
    ASSERT_TRUE(layersConfigFrom(config, plain_config, &error)) << error;
    SimLayers carving(carving_config, 1, &open);
    SimLayers plain(plain_config, 1, &open);
    EXPECT_TRUE(carving.wantsRaysBeyondRange());
    EXPECT_FALSE(plain.wantsRaysBeyondRange());
    carving.onFrame(obs);
    plain.onFrame(obs);
    const hesfm::HelixOccupancy& carved = carving.occupancy();
    const hesfm::HelixOccupancy& kept = plain.occupancy();
    // Along a max-range ray: free out to the range (not beyond), unknown
    // without the switch. Along a ray that leaves the mesh: unknown in both.
    const Eigen::Vector3d origin = obs.origin;
    const Eigen::Vector3d to_far = obs.beyond_range_directions[beyond.size() / 2].cast<double>();
    EXPECT_TRUE(carved.isFree(origin + 4.0 * to_far));
    EXPECT_TRUE(kept.isUnknown(origin + 4.0 * to_far));
    EXPECT_TRUE(carved.isUnknown(origin + 5.0 * to_far));
    // obs.free_directions[i] is the ray of pixel far.free_rays[i].
    std::size_t probed = 0;
    Eigen::Vector3d leaving = Eigen::Vector3d::Zero();
    for (std::size_t i = 0; i < far.free_rays.size(); i += 97) {
        if (beyond.count(far.free_rays[i]) > 0) {
            continue;
        }
        const Eigen::Vector3d d = obs.free_directions[i].cast<double>();
        const Eigen::Vector3d p = origin + 3.5 * d;
        // Away from every max-range ray (they carve their own voxels).
        double nearest = std::numeric_limits<double>::infinity();
        for (const Eigen::Vector3f& b : obs.beyond_range_directions) {
            nearest = std::min(nearest, 3.5 * (b.cast<double>() - d).norm());
        }
        if (nearest < 0.3 || !kept.isUnknown(p)) {
            continue;
        }
        EXPECT_TRUE(carved.isUnknown(p)) << p.transpose();
        leaving = d;
        ++probed;
    }
    EXPECT_GT(probed, 20u);
    double farthest = 0.0;
    std::size_t carved_occupied = 0, kept_occupied = 0;
    for (const auto& voxel : carved.voxels()) {
        carved_occupied += carved.isOccupied(voxel.first) ? 1U : 0U;
        if (carved.isFree(voxel.first)) {
            farthest = std::max(farthest, (carved.centerOf(voxel.first) - origin).norm());
        }
    }
    for (const auto& voxel : kept.voxels()) {
        kept_occupied += kept.isOccupied(voxel.first) ? 1U : 0U;
        ASSERT_EQ(carved.state(voxel.first), kept.state(voxel.first));  // removes nothing
    }
    EXPECT_GT(farthest, 4.3);
    EXPECT_LE(farthest, 4.5 + 0.1 * std::sqrt(3.0));
    EXPECT_EQ(carved_occupied, kept_occupied);
    EXPECT_GT(carved.size(), kept.size());
    EXPECT_EQ(carving.stats().rays_beyond_range, static_cast<long long>(beyond.size()));
    EXPECT_EQ(carving.stats().rays_no_hit, static_cast<long long>(no_hit));
    JsonValue parsed;
    ASSERT_TRUE(parseJson(carving.resultJson(), parsed, &error)) << error;
    EXPECT_TRUE(parsed.find("free_space")->find("carve_max_range")->boolean);
    EXPECT_EQ(parsed.find("free_space")->find("rays_beyond_range")->number,
              static_cast<double>(beyond.size()));
    EXPECT_EQ(parsed.find("free_space")->find("rays_no_hit")->number,
              static_cast<double>(no_hit));
    ASSERT_TRUE(parseJson(plain.resultJson(), parsed, &error)) << error;
    EXPECT_FALSE(parsed.find("free_space")->find("carve_max_range")->boolean);

    // carve_no_return carves both kinds, with or without carve_max_range.
    config.free_space_carve_no_return = true;
    LayersConfig both_config;
    ASSERT_TRUE(layersConfigFrom(config, both_config, &error)) << error;
    both_config.carve_max_range = true;
    SimLayers both(both_config, 1, &open);
    both.onFrame(obs);
    LayersConfig old_switch = both_config;
    old_switch.carve_max_range = false;
    SimLayers old_layer(old_switch, 1, &open);
    old_layer.onFrame(obs);
    EXPECT_EQ(both.occupancy().size(), old_layer.occupancy().size());
    EXPECT_TRUE(both.occupancy().isFree(origin + 3.5 * leaving));
    EXPECT_TRUE(both.occupancy().isFree(origin + 4.0 * to_far));

    // ---- the episode traces without a range limit only when a layer asks ----
    std::vector<SurfaceSample> samples;
    sampleSurface(open, 0.02, 11, samples);
    VoxelSet voxels;
    buildGtVoxels(samples, 0.05, 0.9, voxels);
    for (auto& v : voxels.voxels) {
        v.flags |= kVoxelObservable;
    }
    const MapperSettings settings = protocolMapperSettings();
    const MapBounds bounds = startCentredBounds(Eigen::Vector3d(0.0, 0.0, 1.2), 12.0, -1.0, 4.0,
                                                0.05);
    OracleModel model_a(0.1), model_b(0.1);
    Episode with_layer(config, settings, open, voxels, model_a, bounds, 3);
    Episode without(config, settings, open, voxels, model_b, bounds, 3);
    SimLayers asking(carving_config, 1, &open);
    with_layer.addObserver(&asking);
    EXPECT_TRUE(with_layer.tracesBeyondRange());
    EXPECT_FALSE(without.tracesBeyondRange());
    const StepRecord a = with_layer.observe(renderer, pose, 0.0, 0.0, 0, 0);
    const StepRecord b = without.observe(renderer, pose, 0.0, 0.0, 0, 0);
    EXPECT_EQ(a.rays_beyond_range, static_cast<int>(beyond.size()));
    EXPECT_EQ(a.rays_no_hit, static_cast<int>(no_hit));
    EXPECT_EQ(b.rays_beyond_range, -1);
    EXPECT_NE(stepJson(a).find("\"rays_beyond_range\": " + std::to_string(beyond.size())),
              std::string::npos);
    EXPECT_EQ(stepJson(b).find("rays_beyond_range"), std::string::npos);
    EXPECT_EQ(asking.stats().frames_beyond_range_known, 1);
    // The same frame for the mapper and the metrics.
    EXPECT_EQ(a.returns, b.returns);
    EXPECT_EQ(a.points, b.points);
    EXPECT_EQ(a.in_range, b.in_range);
    EXPECT_DOUBLE_EQ(a.c_s, b.c_s);
    EXPECT_DOUBLE_EQ(a.c_m, b.c_m);
    EXPECT_DOUBLE_EQ(a.k, b.k);
}

// End to end through the simulator: the robot maps the box, drives 6 m with
// its back to it under a strong drift, and comes back to the pose of the first
// sighting. The same view gives the same detection, so the innovation is the
// drift, and the loop closure takes most of it out of the pose estimate.
TEST(HelixSimLayers, ALoopClosureCorrectsThePoseEstimate) {
    const ObjectRoomFixture fx;
    ExecutorConfig exec;
    exec.wall_clock_cap_s = 0.0;
    exec.budget_steps = 8;
    const RobotPose start = makeRobot(-0.5, 0.0, 0.0);
    const std::vector<std::vector<Goal>> script = {
        {makeGoal(-0.5, 0.0, 0.4)},    // a second sighting: the landmark is confirmed
        {makeGoal(-1.2, 0.6, kPi)},    // turn the back to the box ...
        {makeGoal(-1.2, -0.6, kPi)},   // ... and drive up and down
        {makeGoal(-1.2, 0.6, kPi)},
        {makeGoal(-1.2, -0.6, kPi)},
        {makeGoal(-1.2, 0.6, kPi)},
        {makeGoal(-1.2, -0.6, kPi)},
        {makeGoal(-0.5, 0.0, 0.0)},    // back to the first view
    };
    struct Outcome {
        LayerStats stats;
        double error_before_return = 0.0;
        double max_variance_before_return = 0.0;
        int corrections_before_return = 0;
        PlanarTransform drift;
    };
    auto runWith = [&](const char* mode, uint64_t drift_seed) {
        SimConfig config = protocolSimConfig();
        config.drift_q_xy = 0.1;  // far above the protocol levels: 6 m give about 1 m
        config.objects_overrides.emplace_back("loop_closure_mode", mode);
        LayersConfig layers_config;
        std::string error;
        EXPECT_TRUE(layersConfigFrom(config, layers_config, &error)) << error;
        ScriptedPolicy policy;
        policy.script = script;
        SimLayers layers(layers_config, drift_seed, &fx.room);
        const ExecutorRun run =
            runExecutor(fx, exec, policy, start, 1, 2, nullptr, nullptr, &layers);
        Outcome out;
        out.stats = layers.stats();
        out.drift = layers.drift().drift();
        EXPECT_EQ(run.cycles.size(), 8u);
        if (run.cycles.size() == 8u) {
            JsonValue cycle;
            EXPECT_TRUE(parseJson(run.cycles[6], cycle, &error)) << error;
            const JsonValue* before = cycle.find("layers");
            EXPECT_NE(before, nullptr);
            if (before != nullptr) {
                out.error_before_return = before->find("position_error")->number;
                out.max_variance_before_return = before->find("max_landmark_variance")->number;
                out.corrections_before_return =
                    static_cast<int>(before->find("robot_corrections")->number);
            }
        }
        return out;
    };
    int improved = 0;
    for (uint64_t seed : {1u, 2u, 3u, 4u}) {
        const Outcome corrected = runWith("correct_robot", seed);
        const Outcome moved = runWith("move_landmark", seed);
        SCOPED_TRACE("drift seed " + std::to_string(seed));
        // Until the return the two modes are the same episode.
        EXPECT_EQ(corrected.corrections_before_return, 0);
        EXPECT_DOUBLE_EQ(corrected.error_before_return, moved.error_before_return);
        // The landmark drifted past the loop-closure threshold.
        EXPECT_GT(corrected.max_variance_before_return, 0.25);
        // MOVE_LANDMARK never touches the estimate.
        EXPECT_EQ(moved.stats.robot_corrections, 0);
        EXPECT_GE(moved.stats.loop_closure_events, 1);
        // CORRECT_ROBOT closes the loop once and the error drops.
        EXPECT_GE(corrected.stats.loop_closure_events, 1);
        EXPECT_GE(corrected.stats.robot_corrections, 1);
        EXPECT_GT(corrected.stats.correction_gain, 0.0);
        EXPECT_LT(corrected.stats.final_position_error, moved.stats.final_position_error);
        improved += corrected.stats.final_position_error <
                            0.5 * moved.stats.final_position_error
                        ? 1
                        : 0;
        // The yaw is not corrected (the correction is planar).
        EXPECT_DOUBLE_EQ(corrected.drift.yaw, moved.drift.yaw);
        std::printf("  seed %llu: error before the return %.3f m, final %.3f m corrected, "
                    "%.3f m uncorrected, %d correction(s) of %.3f m in total\n",
                    static_cast<unsigned long long>(seed), corrected.error_before_return,
                    corrected.stats.final_position_error, moved.stats.final_position_error,
                    corrected.stats.robot_corrections, corrected.stats.correction_sum);
    }
    EXPECT_GE(improved, 3);  // at least halved in three of the four walks
}

// =============================================================================
// A synthetic world for the planners: a box room with one opening
// =============================================================================

namespace {

/// Room interior x in [0, 4], y in [0, 3], z in [0, 2.4]. Walls, floor and
/// ceiling are occupied, the interior is free, and the +x wall has an opening
/// for y in [0.5, 2.5], z in [0, 2] with unknown space behind it. The map view
/// holds the wall and floor cells.
struct BoxWorld {
    hesfm::HelixOccupancy occupancy;
    hesfm::HelixMapView map{0.05};
    PlannerLayers layers;
    RobotPose robot;

    static bool inOpening(double y, double z) { return y > 0.5 && y < 2.5 && z < 2.0; }

    BoxWorld() {
        // The free-space layer, voxel by voxel (a zero-length ray touches
        // exactly one voxel): the interior is free, the shell around it is
        // occupied, and the shell voxels of the opening stay unknown.
        for (int i = -1; i <= 40; ++i) {
            for (int j = -1; j <= 30; ++j) {
                for (int k = -1; k <= 24; ++k) {
                    const Eigen::Vector3d centre((i + 0.5) * 0.1, (j + 0.5) * 0.1,
                                                 (k + 0.5) * 0.1);
                    const bool interior =
                        i >= 0 && i <= 39 && j >= 0 && j <= 29 && k >= 0 && k <= 23;
                    if (!interior && i == 40 && inOpening(centre.y(), centre.z())) {
                        continue;
                    }
                    occupancy.integrateRay(centre, centre, !interior);
                }
            }
        }

        // Surface points for the map cells.
        const double step = 0.04;
        std::vector<Eigen::Vector3d> hits;
        auto wall = [&](const Eigen::Vector3d& p, bool opening) {
            if (!opening) {
                hits.push_back(p);
            }
        };
        for (double a = 0.02; a < 4.0; a += step) {
            for (double b = 0.02; b < 3.0; b += step) {
                wall(Eigen::Vector3d(a, b, -0.05), false);  // floor
                wall(Eigen::Vector3d(a, b, 2.45), false);   // ceiling
            }
            for (double z = 0.02; z < 2.4; z += step) {
                wall(Eigen::Vector3d(a, -0.05, z), false);
                wall(Eigen::Vector3d(a, 3.05, z), false);
            }
        }
        for (double y = 0.02; y < 3.0; y += step) {
            for (double z = 0.02; z < 2.4; z += step) {
                wall(Eigen::Vector3d(-0.05, y, z), false);
                wall(Eigen::Vector3d(4.05, y, z), inOpening(y, z));
            }
        }

        // Map cells on the surfaces: walls are obstacles, the floor is free.
        hesfm::HelixCell wall_cell;
        wall_cell.pred_class = 0;
        wall_cell.confidence = 0.6f;
        wall_cell.vacuity = 0.4f;
        wall_cell.nav_cost = 100;
        wall_cell.entropy = 0.4f;
        hesfm::HelixCell floor_cell = wall_cell;
        floor_cell.pred_class = 1;
        floor_cell.nav_cost = 0;
        floor_cell.vacuity = 0.2f;
        floor_cell.entropy = 0.2f;
        for (const Eigen::Vector3d& p : hits) {
            map.upsert(p, p.z() < 0.0 ? floor_cell : wall_cell);
        }
        map.finalize();

        layers.occupancy = &occupancy;
        layers.object_layer = true;
        robot = makeRobot(1.0, 1.5, 0.0);
    }

    PolicyInput input(double sim_time = 0.0) const {
        PolicyInput in;
        in.map = &map;
        in.pose = robot;
        in.sim_time = sim_time;
        in.step = 1;
        in.remaining_steps = 30;
        in.remaining_path = 20.0;
        in.extra = const_cast<PlannerLayers*>(&layers);
        return in;
    }
};

std::unique_ptr<Policy> protocolPolicy(const std::string& name, SimConfig* config_out = nullptr,
                                       const KeyValueList& overrides = {}) {
    static SimConfig config;  // must outlive the factory call only
    config = protocolSimConfig();
    config.helix_overrides = overrides;
    PolicyOptions options;
    options.config = &config;
    std::string error;
    std::unique_ptr<Policy> policy = makePolicy(name, options, &error);
    EXPECT_NE(policy, nullptr) << name << ": " << error;
    if (config_out != nullptr) {
        *config_out = config;
    }
    return policy;
}

double goalYawError(const Goal& goal, const Eigen::Vector3d& target) {
    return wrapAngle(goal.yaw - std::atan2(target.y() - goal.y, target.x() - goal.x));
}

}  // namespace

TEST(HelixSimWorld, BoxWorldHasFrontiersAtTheOpeningOnly) {
    const BoxWorld world;
    EXPECT_TRUE(world.occupancy.isFree(Eigen::Vector3d(1.0, 1.5, 1.2)));
    EXPECT_TRUE(world.occupancy.isOccupied(Eigen::Vector3d(4.05, 0.2, 1.2)));
    EXPECT_TRUE(world.occupancy.isFree(Eigen::Vector3d(3.95, 1.5, 1.2)));
    EXPECT_TRUE(world.occupancy.isUnknown(Eigen::Vector3d(4.05, 1.5, 1.2)));
    const std::vector<Eigen::Vector3d> frontiers = world.occupancy.frontierVoxels(0.9, 1.5);
    ASSERT_FALSE(frontiers.empty());
    for (const Eigen::Vector3d& f : frontiers) {
        EXPECT_NEAR(f.x(), 3.95, 1e-9);
        EXPECT_GT(f.y(), 0.5);
        EXPECT_LT(f.y(), 2.5);
    }
    EXPECT_EQ(frontiers.size(), 20u * 6u);  // 2 m of opening, 6 voxel layers in the band
}

// =============================================================================
// HELIX policy
// =============================================================================

TEST(HelixSimHelix, MethodNamesMapToTheTierSwitches) {
    struct Expected {
        const char* name;
        bool p1, p2, p3, p4, landmarks, free_space, entropy;
    };
    const std::vector<Expected> table = {
        {"helix_full", true, true, true, true, true, true, false},
        {"abl_p4", false, false, false, true, false, true, false},
        {"abl_p3p4", false, false, true, true, false, true, false},
        {"abl_p2p3p4", false, true, true, true, true, true, false},
        {"abl_p1p2p3", true, true, true, false, true, true, false},
        {"helix_surface", true, true, true, true, true, false, false},
        {"entropy_ig", false, false, true, true, false, true, true},
        {"abl_p1p2p4", true, true, false, true, true, true, false},
        {"helix_entropy", true, true, true, true, true, true, true},
    };
    std::vector<std::string> names;
    for (const Expected& e : table) {
        names.push_back(e.name);
        HelixMethod m;
        ASSERT_TRUE(findHelixMethod(e.name, m)) << e.name;
        EXPECT_EQ(m.name, e.name);
        EXPECT_EQ(m.p1, e.p1) << e.name;
        EXPECT_EQ(m.p2, e.p2) << e.name;
        EXPECT_EQ(m.p3, e.p3) << e.name;
        EXPECT_EQ(m.p4, e.p4) << e.name;
        EXPECT_EQ(m.landmarks, e.landmarks) << e.name;
        EXPECT_EQ(m.free_space, e.free_space) << e.name;
        EXPECT_EQ(m.entropy_signal, e.entropy) << e.name;

        // The registry builds it and the planner carries the switches.
        const std::unique_ptr<Policy> policy = protocolPolicy(e.name);
        ASSERT_NE(policy, nullptr);
        EXPECT_EQ(policy->name(), e.name);
        const HelixPolicy* helix = dynamic_cast<const HelixPolicy*>(policy.get());
        ASSERT_NE(helix, nullptr);
        const hesfm::HelixPlannerConfig& p = helix->planner().config();
        EXPECT_EQ(p.enable_p1, e.p1) << e.name;
        EXPECT_EQ(p.enable_p2, e.p2) << e.name;
        EXPECT_EQ(p.enable_p3, e.p3) << e.name;
        EXPECT_EQ(p.enable_p4, e.p4) << e.name;
        JsonValue parsed;
        std::string error;
        ASSERT_TRUE(parseJson(policy->describeJson(), parsed, &error)) << error;
    }
    EXPECT_EQ(helixMethodNames(), names);
    HelixMethod none;
    EXPECT_FALSE(findHelixMethod("helix", none));
    EXPECT_FALSE(findHelixMethod("random", none));

    // Every protocol method is registered.
    const std::vector<std::string> registered = policyNames();
    for (const char* name : {"helix_full", "abl_p4", "abl_p3p4", "abl_p2p3p4", "abl_p1p2p3",
                             "helix_surface", "entropy_ig", "nearest_frontier", "fuel_style",
                             "random"}) {
        EXPECT_NE(std::find(registered.begin(), registered.end(), name), registered.end())
            << name;
    }
}

TEST(HelixSimHelix, ParametersComeFromTheFileThenTheProtocolThenTheCommandLine) {
    const SimConfig config = protocolSimConfig();
    HelixPolicyConfig helix;
    std::string error;
    ASSERT_TRUE(loadHelixPolicyConfig(config, "helix_full", helix, &error)) << error;
    const hesfm::HelixPlannerConfig& p = helix.planner;
    const hesfm::HelixUtilityConfig& u = p.utility;

    // Protocol-forced keys.
    EXPECT_DOUBLE_EQ(helix.map_resolution, 0.05);
    EXPECT_DOUBLE_EQ(u.obs_decay, 0.9);
    EXPECT_DOUBLE_EQ(u.sensor.range, config.camera.range_max);
    EXPECT_NEAR(u.sensor.fov_h, config.camera.hfov_deg * kDeg, 1e-9);
    EXPECT_NEAR(u.sensor.fov_v, config.camera.vfov_deg * kDeg, 1e-9);
    EXPECT_NEAR(u.sensor.mount_pitch_down, config.camera.mount_pitch_deg * kDeg, 1e-9);
    EXPECT_EQ(u.body_collision, hesfm::HelixBodyCollision::ANY_CELL);
    EXPECT_TRUE(helix.use_occupancy);
    EXPECT_EQ(u.task_relevance, protocolTaskRelevance());
    ASSERT_EQ(u.task_relevance.size(), 37u);
    EXPECT_DOUBLE_EQ(u.task_relevance[0], 0.2);   // wall
    EXPECT_DOUBLE_EQ(u.task_relevance[1], 0.7);   // floor
    EXPECT_DOUBLE_EQ(u.task_relevance[7], 0.8);   // door
    EXPECT_DOUBLE_EQ(u.task_relevance[21], 0.2);  // ceiling
    EXPECT_DOUBLE_EQ(u.task_relevance[25], 0.3);  // paper
    // ... followed by the simulator's target memory (two keys).
    ASSERT_EQ(helix.applied.size(), config.helix_forced.size() + 2);
    EXPECT_EQ(helix.applied[config.helix_forced.size()].first, "target_memory_radius");
    EXPECT_EQ(helix.applied[config.helix_forced.size()].second, "0.5");
    EXPECT_EQ(helix.applied.back().first, "target_max_attempts");
    EXPECT_EQ(helix.applied.back().second, "2");
    EXPECT_DOUBLE_EQ(p.target_memory_radius, config.target_memory_radius);
    EXPECT_EQ(p.target_max_attempts, config.target_memory_max_attempts);

    // Everything else is config/helix_params.yaml: the library defaults,
    // except that it ships the evaluated planner. The validation leave-one-out
    // removed SN, TR, UR, MC, the no-op filter and the extra frontier rings,
    // so their weights are 0, min_goal_dist is 0 and one ring is left.
    const hesfm::HelixPlannerConfig lib;
    EXPECT_DOUBLE_EQ(u.weights.w_ig, lib.utility.weights.w_ig);
    EXPECT_DOUBLE_EQ(u.weights.w_sn, 0.0);
    EXPECT_DOUBLE_EQ(u.weights.w_tr, 0.0);
    EXPECT_DOUBLE_EQ(u.weights.w_ur, 0.0);
    EXPECT_DOUBLE_EQ(u.weights.w_mc, 0.0);
    EXPECT_DOUBLE_EQ(u.weights.w_risk, lib.utility.weights.w_risk);
    EXPECT_DOUBLE_EQ(u.weights.w_3d, lib.utility.weights.w_3d);
    EXPECT_EQ(u.sensor.num_rays, 256);
    EXPECT_DOUBLE_EQ(u.robot_radius, 0.3);
    EXPECT_DOUBLE_EQ(u.clearance_radius, 0.5);
    EXPECT_FALSE(u.allow_unknown_viewpoint);
    EXPECT_EQ(p.max_goals, 10);
    EXPECT_DOUBLE_EQ(p.risk_gate, 0.85);
    EXPECT_DOUBLE_EQ(p.tau_lc, 0.25);
    EXPECT_DOUBLE_EQ(p.tau_obs, 0.15);
    EXPECT_DOUBLE_EQ(p.lc_standoff, 1.2);
    EXPECT_DOUBLE_EQ(p.reobs_standoff, 1.5);
    EXPECT_EQ(p.num_ring_viewpoints, 8);
    EXPECT_DOUBLE_EQ(p.tau_vacuity, 0.25);
    EXPECT_EQ(p.coarse_factor, 4);
    EXPECT_EQ(p.min_cluster_size, 2);
    EXPECT_EQ(p.max_clusters, 15);
    EXPECT_DOUBLE_EQ(p.frontier_cluster_radius, 0.5);
    EXPECT_EQ(p.min_frontier_cluster, 5);
    EXPECT_EQ(p.frontier_standoff_factors, (std::vector<double>{0.7}));
    EXPECT_EQ(lib.frontier_standoff_factors, (std::vector<double>{0.25, 0.45, 0.7}));
    EXPECT_DOUBLE_EQ(p.bonus_lc, 0.3);
    EXPECT_DOUBLE_EQ(p.bonus_frontier, 0.0);
    EXPECT_DOUBLE_EQ(p.dedup_dist, 0.25);
    // Repeat discount and target memory: the library defaults. The no-op
    // filter is off in the shipped file (min_goal_dist 0; library 0.3).
    EXPECT_DOUBLE_EQ(u.repeat_decay, 0.7);
    EXPECT_DOUBLE_EQ(u.repeat_decay, lib.utility.repeat_decay);
    EXPECT_TRUE(u.ig_counts_unknown);
    EXPECT_DOUBLE_EQ(p.min_goal_dist, 0.0);
    EXPECT_DOUBLE_EQ(lib.min_goal_dist, 0.3);
    EXPECT_NEAR(p.min_goal_yaw, 20.0 * kDeg, 1e-7);
    EXPECT_NEAR(p.min_goal_yaw, lib.min_goal_yaw, 1e-7);
    EXPECT_DOUBLE_EQ(p.target_memory_radius, lib.target_memory_radius);
    EXPECT_EQ(p.target_max_attempts, lib.target_max_attempts);

    // Command-line overrides come last and are recorded.
    SimConfig overridden = config;
    overridden.helix_overrides = {{"tau_lc", "0.4"}, {"frontier_standoff_factors", "[0.3, 0.5]"}};
    ASSERT_TRUE(loadHelixPolicyConfig(overridden, "abl_p4", helix, &error)) << error;
    EXPECT_DOUBLE_EQ(helix.planner.tau_lc, 0.4);
    EXPECT_EQ(helix.planner.frontier_standoff_factors, (std::vector<double>{0.3, 0.5}));
    EXPECT_EQ(helix.applied.size(), config.helix_forced.size() + 4);
    EXPECT_EQ(helix.applied.back().first, "frontier_standoff_factors");
    EXPECT_FALSE(helix.planner.enable_p1);
    EXPECT_TRUE(helix.planner.enable_p4);

    // Every new key is a --set key: the old-behaviour switch.
    overridden.helix_overrides = {{"repeat_decay", "1"},
                                  {"ig_counts_unknown", "false"},
                                  {"min_goal_dist", "0"},
                                  {"min_goal_yaw", "0.1"},
                                  {"frontier_standoff_factors", "[0.7]"},
                                  {"target_max_attempts", "0"},
                                  {"target_memory_radius", "0.25"}};
    ASSERT_TRUE(loadHelixPolicyConfig(overridden, "helix_full", helix, &error)) << error;
    EXPECT_DOUBLE_EQ(helix.planner.utility.repeat_decay, 1.0);
    EXPECT_FALSE(helix.planner.utility.ig_counts_unknown);
    EXPECT_DOUBLE_EQ(helix.planner.min_goal_dist, 0.0);
    EXPECT_DOUBLE_EQ(helix.planner.min_goal_yaw, 0.1);
    EXPECT_EQ(helix.planner.frontier_standoff_factors, (std::vector<double>{0.7}));
    EXPECT_EQ(helix.planner.target_max_attempts, 0);  // the command line beats sim.target_memory
    EXPECT_DOUBLE_EQ(helix.planner.target_memory_radius, 0.25);
    // ... and the result lists them.
    JsonValue described;
    ASSERT_TRUE(parseJson(helixPlannerConfigJson(helix), described, &error)) << error;
    EXPECT_DOUBLE_EQ(described.find("repeat_decay")->number, 1.0);
    EXPECT_FALSE(described.find("ig_counts_unknown")->boolean);
    EXPECT_DOUBLE_EQ(described.find("min_goal_dist")->number, 0.0);
    EXPECT_NEAR(described.find("min_goal_yaw")->number, 0.1, 1e-9);
    EXPECT_EQ(described.find("target_max_attempts")->number, 0.0);
    EXPECT_DOUBLE_EQ(described.find("target_memory_radius")->number, 0.25);
    ASSERT_NE(described.find("frontier_standoff_factors"), nullptr);
    // The simulator's target memory reaches the planner of every method.
    SimConfig other_memory = config;
    other_memory.target_memory_radius = 0.8;
    other_memory.target_memory_max_attempts = 1;
    ASSERT_TRUE(loadHelixPolicyConfig(other_memory, "abl_p4", helix, &error)) << error;
    EXPECT_DOUBLE_EQ(helix.planner.target_memory_radius, 0.8);
    EXPECT_EQ(helix.planner.target_max_attempts, 1);
    // Values out of range are refused.
    for (const std::pair<const char*, const char*>& bad :
         {std::make_pair("repeat_decay", "0"), std::make_pair("repeat_decay", "1.5"),
          std::make_pair("repeat_decay", "-0.2"), std::make_pair("target_max_attempts", "-1"),
          std::make_pair("target_memory_radius", "-0.5"),
          std::make_pair("ig_counts_unknown", "maybe")}) {
        overridden.helix_overrides = {{bad.first, bad.second}};
        EXPECT_FALSE(loadHelixPolicyConfig(overridden, "helix_full", helix, &error))
            << bad.first << "=" << bad.second;
        EXPECT_NE(error.find(bad.first), std::string::npos);
    }

    // The tier switches belong to the method; a typo is an error.
    overridden.helix_overrides = {{"enable_p3", "true"}};
    EXPECT_FALSE(loadHelixPolicyConfig(overridden, "abl_p4", helix, &error));
    EXPECT_NE(error.find("enable_p3"), std::string::npos);
    overridden.helix_overrides = {{"tau_lcc", "0.4"}};
    EXPECT_FALSE(loadHelixPolicyConfig(overridden, "helix_full", helix, &error));
    EXPECT_NE(error.find("tau_lcc"), std::string::npos);
    overridden.helix_overrides = {{"tau_lc", "high"}};
    EXPECT_FALSE(loadHelixPolicyConfig(overridden, "helix_full", helix, &error));
    overridden.helix_overrides.clear();
    EXPECT_FALSE(loadHelixPolicyConfig(overridden, "no_such_method", helix, &error));

    // The factory refuses --policy-set and reports a bad override.
    SimConfig sim = config;
    PolicyOptions options;
    options.config = &sim;
    options.params["radius"] = "3";
    EXPECT_EQ(makePolicy("helix_full", options, &error), nullptr);
    options.params.clear();
    sim.helix_overrides = {{"enable_p1", "false"}};
    EXPECT_EQ(makePolicy("helix_full", options, &error), nullptr);
    EXPECT_NE(error.find("enable_p1"), std::string::npos);
}

TEST(HelixSimHelix, PlansValidGoalsAndIsDeterministic) {
    const BoxWorld world;
    const std::unique_ptr<Policy> a = protocolPolicy("helix_full");
    const std::unique_ptr<Policy> b = protocolPolicy("helix_full");
    const HelixPolicy* helix = dynamic_cast<const HelixPolicy*>(a.get());
    ASSERT_NE(helix, nullptr);

    const std::vector<Goal> goals = a->plan(world.input(10.0));
    ASSERT_FALSE(goals.empty());
    ASSERT_LE(goals.size(), 10u);
    const hesfm::HelixUtility& utility = helix->planner().utility();
    for (std::size_t i = 0; i < goals.size(); ++i) {
        const Goal& g = goals[i];
        // At the flight height, in known free space, clear of every surface.
        EXPECT_DOUBLE_EQ(g.z, 1.2);
        EXPECT_TRUE(utility.viewpointValid(world.map, &world.occupancy,
                                           Eigen::Vector3d(g.x, g.y, g.z)));
        EXPECT_TRUE(world.occupancy.isFree(Eigen::Vector3d(g.x, g.y, g.z)));
        if (i > 0) {
            EXPECT_LE(g.score, goals[i - 1].score);  // ranked, no loop closure here
        }
        const hesfm::HelixCandidate& c = helix->lastCandidates()[i];
        EXPECT_EQ(g.type, helixGoalTypeName(c.type));
        EXPECT_DOUBLE_EQ(g.score, c.score);
        EXPECT_NEAR(goalYawError(g, c.target), 0.0, 1e-9);  // faces its target
    }
    EXPECT_FALSE(helix->lastStats().legacy_frontiers_used);
    EXPECT_EQ(helix->lastStats().num_frontier_cells, 120u);
    EXPECT_GT(helix->lastStats().num_vacuity_clusters, 0u);

    // The frontier tier alone: every goal looks at the opening from one of
    // the tier-4 standoffs, 0.25, 0.45 or 0.7 x the sensor range.
    const std::unique_ptr<Policy> frontier_only = protocolPolicy("abl_p4");
    const std::vector<Goal> frontier_goals = frontier_only->plan(world.input(10.0));
    ASSERT_FALSE(frontier_goals.empty());
    const HelixPolicy* p4 = dynamic_cast<const HelixPolicy*>(frontier_only.get());
    for (std::size_t i = 0; i < frontier_goals.size(); ++i) {
        const Goal& g = frontier_goals[i];
        const hesfm::HelixCandidate& c = p4->lastCandidates()[i];
        EXPECT_EQ(g.type, "frontier");
        EXPECT_NEAR(c.target.x(), 3.95, 1e-9);
        const double standoff = std::hypot(g.x - c.target.x(), g.y - c.target.y());
        EXPECT_TRUE(std::fabs(standoff - 0.25 * 4.5) < 1e-9 ||
                    std::fabs(standoff - 0.45 * 4.5) < 1e-9 ||
                    std::fabs(standoff - 0.7 * 4.5) < 1e-9)
            << standoff;
        EXPECT_NEAR(goalYawError(g, c.target), 0.0, 1e-9);
        EXPECT_TRUE(utility.viewpointValid(world.map, &world.occupancy,
                                           Eigen::Vector3d(g.x, g.y, g.z)));
    }

    // Two policies, same input: the same goals and the same log, bit for bit.
    const std::vector<Goal> again = b->plan(world.input(10.0));
    ASSERT_EQ(goals.size(), again.size());
    for (std::size_t i = 0; i < goals.size(); ++i) {
        EXPECT_EQ(goals[i].x, again[i].x);
        EXPECT_EQ(goals[i].y, again[i].y);
        EXPECT_EQ(goals[i].yaw, again[i].yaw);
        EXPECT_EQ(goals[i].score, again[i].score);
        EXPECT_EQ(goals[i].type, again[i].type);
    }
    CycleFeedback feedback;
    feedback.executed = 0;
    a->onCycle(feedback);
    b->onCycle(feedback);
    EXPECT_EQ(a->cycleJson(), b->cycleJson());
    EXPECT_EQ(a->describeJson(), b->describeJson());
    JsonValue parsed;
    std::string error;
    ASSERT_TRUE(parseJson(a->cycleJson(), parsed, &error)) << error << a->cycleJson();
    const JsonValue* executed = parsed.find("executed");
    ASSERT_NE(executed, nullptr);
    ASSERT_NE(executed->find("terms"), nullptr);
    for (const char* term : {"ig", "sn", "tr", "ur", "mc", "risk", "c3d", "total"}) {
        EXPECT_NE(executed->find("terms")->find(term), nullptr) << term;
    }
    EXPECT_NEAR(executed->find("score")->number, goals[0].score, 1e-6);
    ASSERT_NE(parsed.find("tiers"), nullptr);
    for (const char* tier :
         {"loop_closure", "object_reobservation", "semantic_uncertainty", "frontier"}) {
        const JsonValue* t = parsed.find("tiers")->find(tier);
        ASSERT_NE(t, nullptr) << tier;
        EXPECT_NE(t->find("generated"), nullptr);
        EXPECT_NE(t->find("rejected")->find("invalid_viewpoint"), nullptr);
        EXPECT_NE(t->find("rejected")->find("at_robot"), nullptr);
    }
    ASSERT_NE(parsed.find("blocked_clusters"), nullptr);
    EXPECT_EQ(parsed.find("blocked_clusters")->find("frontier")->number, 0.0);
    EXPECT_EQ(parsed.find("blocked_clusters")->find("semantic_uncertainty")->number, 0.0);
    EXPECT_EQ(parsed.find("target_memory")->find("targets")->number, 0.0);
    EXPECT_EQ(parsed.find("landmarks")->number, 0.0);
    EXPECT_FALSE(parsed.find("lc_active")->boolean);

    // The same policy asked again later gives the same goals (no hidden state).
    const std::vector<Goal> later = a->plan(world.input(12.0));
    ASSERT_EQ(goals.size(), later.size());
    for (std::size_t i = 0; i < goals.size(); ++i) {
        EXPECT_EQ(goals[i].x, later[i].x);
        EXPECT_EQ(goals[i].score, later[i].score);
    }
    // No map: no goal, no crash.
    PolicyInput empty;
    EXPECT_TRUE(a->plan(empty).empty());
    EXPECT_NE(a->cycleJson().find("\"executed\": null"), std::string::npos);
}

TEST(HelixSimHelix, MethodsDifferOnlyInWhatThePlannerGets) {
    BoxWorld world;
    // One drifted, confirmed landmark: a loop-closure target.
    hesfm::HelixLandmark landmark;
    landmark.id = 3;
    landmark.position = Eigen::Vector3d(2.6, 0.8, 0.5);
    landmark.position_cov = Eigen::Matrix3d::Identity() * 0.4;
    landmark.class_id = 4;
    landmark.confirmed = true;
    world.layers.landmarks = {landmark};

    auto planWith = [&](const char* name, std::vector<Goal>& goals) {
        std::unique_ptr<Policy> policy = protocolPolicy(name);
        goals = policy->plan(world.input(5.0));
        return policy;
    };
    auto count = [](const std::vector<Goal>& goals, const std::string& type) {
        return std::count_if(goals.begin(), goals.end(),
                             [&](const Goal& g) { return g.type == type; });
    };
    std::vector<Goal> full, p4, p3p4, p2p3p4, p1p2p3, surface, entropy;
    const auto pol_full = planWith("helix_full", full);
    const auto pol_p4 = planWith("abl_p4", p4);
    const auto pol_p3p4 = planWith("abl_p3p4", p3p4);
    const auto pol_p2p3p4 = planWith("abl_p2p3p4", p2p3p4);
    const auto pol_p1p2p3 = planWith("abl_p1p2p3", p1p2p3);
    const auto pol_surface = planWith("helix_surface", surface);
    const auto pol_entropy = planWith("entropy_ig", entropy);

    // helix_full: the loop-closure goal preempts slot 0 and faces the landmark
    // from the standoff distance.
    ASSERT_FALSE(full.empty());
    EXPECT_EQ(full[0].type, "loop_closure");
    EXPECT_NEAR(std::hypot(full[0].x - 2.6, full[0].y - 0.8), 1.2, 1e-9);
    EXPECT_NEAR(goalYawError(full[0], landmark.position), 0.0, 1e-9);
    EXPECT_NE(pol_full->cycleJson().find("\"landmarks\": 1"), std::string::npos);
    EXPECT_NE(pol_full->cycleJson().find("\"lc_active\": true"), std::string::npos);
    EXPECT_NE(pol_full->cycleJson().find("\"lc_activated\": true"), std::string::npos);

    // Frontier only.
    ASSERT_FALSE(p4.empty());
    EXPECT_EQ(count(p4, "frontier"), static_cast<long>(p4.size()));
    EXPECT_NE(pol_p4->cycleJson().find("\"landmarks\": 0"), std::string::npos);
    // Utility only: no landmark reaches the planner.
    ASSERT_FALSE(p3p4.empty());
    EXPECT_EQ(count(p3p4, "loop_closure") + count(p3p4, "object_reobservation"), 0);
    EXPECT_GT(count(p3p4, "semantic_uncertainty"), 0);
    EXPECT_NE(pol_p3p4->cycleJson().find("\"landmarks\": 0"), std::string::npos);
    // P2 without P1: the landmark is a re-observation target, never a loop closure.
    EXPECT_EQ(count(p2p3p4, "loop_closure"), 0);
    EXPECT_EQ(dynamic_cast<const HelixPolicy*>(pol_p2p3p4.get())
                  ->lastStats()
                  .tier(hesfm::HelixGoalType::OBJECT_REOBSERVATION)
                  .generated,
              8);
    EXPECT_NE(pol_p2p3p4->cycleJson().find("\"landmarks\": 1"), std::string::npos);
    // No frontier tier.
    ASSERT_FALSE(p1p2p3.empty());
    EXPECT_EQ(p1p2p3[0].type, "loop_closure");
    EXPECT_EQ(count(p1p2p3, "frontier"), 0);
    // Surface only: the free-space layer is withheld, the legacy frontier rule runs.
    const HelixPolicy* surface_policy = dynamic_cast<const HelixPolicy*>(pol_surface.get());
    EXPECT_TRUE(surface_policy->lastStats().legacy_frontiers_used);
    EXPECT_NE(pol_surface->cycleJson().find("\"free_space\": false"), std::string::npos);
    EXPECT_NE(pol_full->cycleJson().find("\"free_space\": true"), std::string::npos);

    // entropy_ig = abl_p3p4 on a view whose vacuity is the entropy. In this
    // world the two signals are equal in every cell, so the goals are equal.
    ASSERT_EQ(entropy.size(), p3p4.size());
    for (std::size_t i = 0; i < entropy.size(); ++i) {
        EXPECT_EQ(entropy[i].x, p3p4[i].x);
        EXPECT_EQ(entropy[i].y, p3p4[i].y);
        EXPECT_EQ(entropy[i].yaw, p3p4[i].yaw);
        EXPECT_EQ(entropy[i].score, p3p4[i].score);
        EXPECT_EQ(entropy[i].type, p3p4[i].type);
    }
    // Change the entropy only: abl_p3p4 does not move, entropy_ig does.
    hesfm::HelixMapView changed(0.05);
    for (const auto& entry : world.map.cells()) {
        hesfm::HelixCell cell = entry.second;
        cell.entropy = cell.pred_class == 0 ? 0.9f : 0.05f;
        changed.upsert(world.map.centerOf(entry.first), cell);
    }
    changed.finalize();
    PolicyInput input = world.input(5.0);
    input.map = &changed;
    const std::vector<Goal> p3p4_changed = protocolPolicy("abl_p3p4")->plan(input);
    const std::vector<Goal> entropy_changed = protocolPolicy("entropy_ig")->plan(input);
    ASSERT_EQ(p3p4_changed.size(), p3p4.size());
    for (std::size_t i = 0; i < p3p4.size(); ++i) {
        EXPECT_EQ(p3p4_changed[i].score, p3p4[i].score);
    }
    ASSERT_FALSE(entropy_changed.empty());
    EXPECT_NE(entropy_changed[0].score, entropy[0].score);

    // The entropy view itself.
    const hesfm::HelixMapView view = entropySignalView(changed);
    ASSERT_EQ(view.size(), changed.size());
    double total = 0.0;
    for (const auto& entry : changed.cells()) {
        const hesfm::HelixCell* cell = view.at(entry.first);
        ASSERT_NE(cell, nullptr);
        EXPECT_EQ(cell->vacuity, entry.second.entropy);
        EXPECT_EQ(cell->entropy, entry.second.entropy);
        EXPECT_EQ(cell->pred_class, entry.second.pred_class);
        EXPECT_EQ(cell->confidence, entry.second.confidence);
        EXPECT_EQ(cell->nav_cost, entry.second.nav_cost);
        total += static_cast<double>(entry.second.entropy);
    }
    EXPECT_NEAR(view.totalVacuity(), total, 1e-6 * total);
}

namespace {

/// The executor's verdicts on the first goals of a plan, as feedback.
CycleFeedback verdicts(const std::vector<std::string>& examined) {
    CycleFeedback feedback;
    feedback.examined = examined;
    feedback.executed = -1;
    for (std::size_t i = 0; i < examined.size(); ++i) {
        if (examined[i].empty()) {
            feedback.executed = static_cast<int>(i);
        }
    }
    return feedback;
}

/// `count` verdicts "unreachable" (which the target memory ignores) with the
/// given ones set.
std::vector<std::string> verdictList(int count,
                                     const std::vector<std::pair<int, std::string>>& set) {
    std::vector<std::string> examined(static_cast<std::size_t>(count), "unreachable");
    for (const auto& kv : set) {
        examined[static_cast<std::size_t>(kv.first)] = kv.second;
    }
    return examined;
}

/// Index of the goal whose target is `target`, -1 if there is none.
int goalLookingAt(const std::vector<Eigen::Vector3d>& targets, const Eigen::Vector3d& target) {
    for (std::size_t i = 0; i < targets.size(); ++i) {
        if ((targets[i] - target).norm() < 1e-9) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

/// The first three goal indices (ascending) whose targets are pairwise more
/// than `apart` from each other. Adjacent frontier clusters can be closer
/// than the memory radius, so the tests pick targets that are not.
bool pickApart(const std::vector<Eigen::Vector3d>& targets, double apart, int pick[3]) {
    const int n = static_cast<int>(targets.size());
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            for (int k = j + 1; k < n; ++k) {
                if ((targets[i] - targets[j]).norm() > apart &&
                    (targets[i] - targets[k]).norm() > apart &&
                    (targets[j] - targets[k]).norm() > apart) {
                    pick[0] = i;
                    pick[1] = j;
                    pick[2] = k;
                    return true;
                }
            }
        }
    }
    return false;
}

/// The targets of `targets` that `memory` does not block, sorted.
std::vector<Eigen::Vector3d> sortedTargets(std::vector<Eigen::Vector3d> targets,
                                           const hesfm::HelixTargetMemory* memory = nullptr) {
    if (memory != nullptr) {
        targets.erase(std::remove_if(targets.begin(), targets.end(),
                                     [memory](const Eigen::Vector3d& t) {
                                         return memory->blocked(t);
                                     }),
                      targets.end());
    }
    std::sort(targets.begin(), targets.end(),
              [](const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
                  return std::lexicographical_compare(a.data(), a.data() + 3, b.data(),
                                                      b.data() + 3);
              });
    return targets;
}

void expectSameTargets(const std::vector<Eigen::Vector3d>& got,
                       const std::vector<Eigen::Vector3d>& expected) {
    const std::vector<Eigen::Vector3d> a = sortedTargets(got);
    const std::vector<Eigen::Vector3d> b = sortedTargets(expected);
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        EXPECT_LT((a[i] - b[i]).norm(), 1e-9);
    }
}

std::size_t countBlocked(const std::vector<hesfm::HelixCluster>& clusters,
                         const hesfm::HelixTargetMemory& memory) {
    std::size_t blocked = 0;
    for (const hesfm::HelixCluster& c : clusters) {
        blocked += memory.blocked(c.centroid) ? 1U : 0U;
    }
    return blocked;
}

std::vector<Eigen::Vector3d> targetsOf(const HelixPolicy& policy) {
    std::vector<Eigen::Vector3d> out;
    for (const hesfm::HelixCandidate& c : policy.lastCandidates()) {
        out.push_back(c.target);
    }
    return out;
}

std::vector<Eigen::Vector3d> targetsOf(const std::vector<FrontierGoal>& goals) {
    std::vector<Eigen::Vector3d> out;
    for (const FrontierGoal& g : goals) {
        out.push_back(g.centroid);
    }
    return out;
}

}  // namespace

// The two target-memory rules: an executed goal or a stall is one attempt at
// its target (blocked after two); a goal that is not navigable blocks its
// target at once. Nothing else is remembered.
TEST(HelixSimHelix, TargetMemoryFollowsTheTwoRules) {
    EXPECT_EQ(targetOutcome(""), TargetOutcome::ATTEMPT);
    EXPECT_EQ(targetOutcome(rejectReasonName(RejectReason::STALL)), TargetOutcome::ATTEMPT);
    EXPECT_EQ(targetOutcome(rejectReasonName(RejectReason::NOT_NAVIGABLE)), TargetOutcome::REFUSED);
    EXPECT_EQ(targetOutcome(rejectReasonName(RejectReason::UNREACHABLE)), TargetOutcome::NONE);
    EXPECT_EQ(targetOutcome(rejectReasonName(RejectReason::INVALID)), TargetOutcome::NONE);

    const BoxWorld world;
    SimConfig config;
    // The shipped planner has one frontier ring; the box world needs the three
    // rings of the original design to offer three well separated targets.
    const std::unique_ptr<Policy> policy = protocolPolicy(
        "abl_p4", &config, {{"frontier_standoff_factors", "[0.25, 0.45, 0.7]"}});
    HelixPolicy* helix = dynamic_cast<HelixPolicy*>(policy.get());
    ASSERT_NE(helix, nullptr);
    // The simulator's parameters are the planner's.
    EXPECT_DOUBLE_EQ(helix->planner().targetMemory().radius(), config.target_memory_radius);
    EXPECT_EQ(helix->planner().targetMemory().maxAttempts(), config.target_memory_max_attempts);
    EXPECT_EQ(helix->planner().targetMemory().maxAttempts(), 2);

    const std::vector<Goal> first = policy->plan(world.input(0.0));
    const std::vector<Eigen::Vector3d> targets = targetsOf(*helix);
    const std::vector<hesfm::HelixCluster> clusters =
        helix->planner().clusterFrontiers(world.map, &world.occupancy, 1.2);
    EXPECT_EQ(helix->lastStats().num_frontier_clusters, clusters.size());
    int pick[3];
    ASSERT_TRUE(pickApart(targets, 0.6, pick)) << first.size() << " goals";
    const Eigen::Vector3d refused = targets[static_cast<std::size_t>(pick[0])];
    const Eigen::Vector3d unreachable = targets[static_cast<std::size_t>(pick[1])];
    const Eigen::Vector3d attempted = targets[static_cast<std::size_t>(pick[2])];

    // Step 1: one goal not navigable, one unreachable, the last one executed.
    policy->onCycle(verdicts(
        verdictList(pick[2] + 1, {{pick[0], "not_navigable"}, {pick[2], ""}})));
    const hesfm::HelixTargetMemory& memory = helix->planner().targetMemory();
    EXPECT_TRUE(memory.blocked(refused));        // at once
    EXPECT_EQ(memory.attempts(refused), 0);
    EXPECT_FALSE(memory.blocked(unreachable));   // unreachable: not remembered
    EXPECT_EQ(memory.attempts(unreachable), 0);
    EXPECT_FALSE(memory.blocked(attempted));     // one attempt
    EXPECT_EQ(memory.attempts(attempted), 1);
    EXPECT_EQ(memory.size(), 2u);
    JsonValue parsed;
    std::string error;
    ASSERT_TRUE(parseJson(policy->cycleJson(), parsed, &error)) << error;
    EXPECT_EQ(parsed.find("target_memory")->find("targets")->number, 2.0);
    EXPECT_EQ(parsed.find("target_memory")->find("blocked")->number, 1.0);
    EXPECT_EQ(parsed.find("executed")->find("rank")->number, static_cast<double>(pick[2]));

    // Step 2: the clusters the refused target blocks are gone, the others
    // are offered again.
    policy->plan(world.input(2.0));
    const std::vector<Eigen::Vector3d> second = targetsOf(*helix);
    expectSameTargets(second, sortedTargets(targets, &memory));
    EXPECT_EQ(goalLookingAt(second, refused), -1);
    ASSERT_GE(goalLookingAt(second, unreachable), 0);
    const int attempted_again = goalLookingAt(second, attempted);
    ASSERT_GE(attempted_again, 0);
    const std::size_t blocked_2 = countBlocked(clusters, memory);
    EXPECT_GE(blocked_2, 1u);
    EXPECT_EQ(helix->lastStats().num_frontier_clusters_blocked, blocked_2);
    EXPECT_EQ(helix->lastStats().num_frontier_clusters, clusters.size() - blocked_2);
    // The robot stands at that viewpoint already (a stall): the second attempt.
    policy->onCycle(verdicts(verdictList(attempted_again + 1, {{attempted_again, "stall"}})));
    EXPECT_EQ(memory.attempts(attempted), 2);
    EXPECT_TRUE(memory.blocked(attempted));
    ASSERT_TRUE(parseJson(policy->cycleJson(), parsed, &error)) << error;
    EXPECT_EQ(parsed.find("blocked_clusters")->find("frontier")->number,
              static_cast<double>(blocked_2));
    EXPECT_TRUE(parsed.find("executed")->isNull());

    // Step 3: both are skipped; the unreachable one is still offered.
    policy->plan(world.input(4.0));
    const std::vector<Eigen::Vector3d> third = targetsOf(*helix);
    expectSameTargets(third, sortedTargets(targets, &memory));
    EXPECT_EQ(goalLookingAt(third, refused), -1);
    EXPECT_EQ(goalLookingAt(third, attempted), -1);
    EXPECT_GE(goalLookingAt(third, unreachable), 0);
    const std::size_t blocked_3 = countBlocked(clusters, memory);
    EXPECT_GT(blocked_3, blocked_2);
    EXPECT_EQ(helix->lastStats().num_frontier_clusters_blocked, blocked_3);
    policy->onCycle(verdicts({}));

    // The result: parameters, targets, and the clusters skipped over all steps.
    ASSERT_TRUE(parseJson(policy->describeJson(), parsed, &error)) << error;
    const JsonValue* summary = parsed.find("target_memory");
    ASSERT_NE(summary, nullptr);
    EXPECT_DOUBLE_EQ(summary->find("radius")->number, 0.5);
    EXPECT_EQ(summary->find("max_attempts")->number, 2.0);
    EXPECT_EQ(summary->find("targets")->number, 2.0);
    EXPECT_EQ(summary->find("blocked")->number, 2.0);
    EXPECT_EQ(summary->find("blocked_clusters")->number,
              static_cast<double>(blocked_2 + blocked_3));
    EXPECT_EQ(parsed.find("counters")->find("blocked_clusters")->find("frontier")->number,
              static_cast<double>(blocked_2 + blocked_3));
    EXPECT_EQ(parsed.find("planner")->find("target_max_attempts")->number, 2.0);

    // Off from the command line: the same verdicts change nothing.
    const std::unique_ptr<Policy> off =
        protocolPolicy("abl_p4", nullptr,
                       {{"frontier_standoff_factors", "[0.25, 0.45, 0.7]"},
                        {"target_max_attempts", "0"}});
    const std::vector<Goal> off_first = off->plan(world.input(0.0));
    ASSERT_EQ(off_first.size(), first.size());
    off->onCycle(verdicts({"not_navigable", "stall", ""}));
    off->onCycle(verdicts({"not_navigable", "stall", "stall"}));
    const std::vector<Goal> off_again = off->plan(world.input(2.0));
    ASSERT_EQ(off_again.size(), first.size());
    for (std::size_t i = 0; i < first.size(); ++i) {
        EXPECT_EQ(off_again[i].x, first[i].x);
        EXPECT_EQ(off_again[i].y, first[i].y);
        EXPECT_EQ(off_again[i].score, first[i].score);
    }
    EXPECT_EQ(dynamic_cast<HelixPolicy*>(off.get())->planner().targetMemory().size(), 0u);
}

// =============================================================================
// Frontier baselines
// =============================================================================

TEST(HelixSimBaselines, NearestFrontierGoesToTheNearestCluster) {
    const BoxWorld world;
    const std::unique_ptr<Policy> policy = protocolPolicy("nearest_frontier");
    NearestFrontierPolicy* nearest = dynamic_cast<NearestFrontierPolicy*>(policy.get());
    ASSERT_NE(nearest, nullptr);
    EXPECT_EQ(policy->name(), "nearest_frontier");

    // The robot is nearer to the low-y end of the opening.
    PolicyInput input = world.input();
    input.pose = makeRobot(1.0, 0.8, 0.0);
    const std::vector<Goal> goals = policy->plan(input);
    const std::vector<FrontierGoal>& ranked = nearest->lastGoals();
    ASSERT_GE(goals.size(), 2u);  // 2 m of opening, 0.5 m clusters
    ASSERT_EQ(goals.size(), ranked.size());

    HelixPolicyConfig helix;
    std::string error;
    ASSERT_TRUE(loadHelixPolicyConfig(protocolSimConfig(), "helix_full", helix, &error)) << error;
    const hesfm::HelixPlanner planner(helix.planner);
    const std::vector<hesfm::HelixCluster> clusters =
        planner.clusterFrontiers(world.map, &world.occupancy, 1.2);
    EXPECT_EQ(ranked.size(), clusters.size());  // same clusters as HELIX tier 4

    const Eigen::Vector3d robot(1.0, 0.8, 1.2);
    for (std::size_t i = 0; i < goals.size(); ++i) {
        const Goal& g = goals[i];
        const FrontierGoal& f = ranked[i];
        EXPECT_EQ(g.type, "frontier");
        EXPECT_DOUBLE_EQ(g.z, 1.2);
        const Eigen::Vector3d position(g.x, g.y, g.z);
        // Valid, facing the frontier, on the first ring.
        EXPECT_TRUE(planner.utility().viewpointValid(world.map, &world.occupancy, position));
        const hesfm::HelixCluster& cluster = clusters[static_cast<std::size_t>(f.cluster)];
        EXPECT_LT((cluster.centroid - f.centroid).norm(), 1e-12);
        EXPECT_NEAR(goalYawError(g, cluster.centroid), 0.0, 1e-9);
        EXPECT_NEAR(std::hypot(g.x - cluster.centroid.x(), g.y - cluster.centroid.y()), 1.0,
                    1e-9);
        EXPECT_DOUBLE_EQ(f.radius, 1.0);
        // Among the valid samples of that ring it is the one nearest to the robot.
        for (const Eigen::Isometry3d& pose :
             hesfm::HelixPlanner::ringViewpoints(cluster.centroid, 1.0, 1.2, 12)) {
            if (planner.utility().viewpointValid(world.map, &world.occupancy,
                                                 pose.translation())) {
                EXPECT_LE(std::hypot(g.x - robot.x(), g.y - robot.y()),
                          std::hypot(pose.translation().x() - robot.x(),
                                     pose.translation().y() - robot.y()) + 1e-12);
            }
        }
        // Ranking: straight-line distance robot -> centroid, nearest first.
        EXPECT_NEAR(f.distance,
                    std::hypot(cluster.centroid.x() - robot.x(), cluster.centroid.y() - robot.y()),
                    1e-12);
        EXPECT_DOUBLE_EQ(g.score, -f.distance);
        if (i > 0) {
            EXPECT_GE(f.distance, ranked[i - 1].distance);
        }
    }
    EXPECT_LT(ranked.front().centroid.y(), ranked.back().centroid.y());  // low y is nearer

    // The fallback radii: with the 1.0 m ring blocked by a wall of map cells,
    // the 1.5 m ring is used.
    hesfm::HelixMapView blocked(0.05);
    for (const auto& entry : world.map.cells()) {
        blocked.upsert(world.map.centerOf(entry.first), entry.second);
    }
    hesfm::HelixCell pillar;
    pillar.pred_class = 0;
    pillar.nav_cost = 100;
    for (double x = 2.8; x < 3.975; x += 0.05) {
        for (double y = 0.1; y < 2.9; y += 0.05) {
            blocked.upsert(Eigen::Vector3d(x, y, 1.2), pillar);
        }
    }
    blocked.finalize();
    const std::vector<FrontierGoal> far =
        nearest->rank(blocked, world.occupancy, makeRobot(1.0, 0.8, 0.0));
    ASSERT_FALSE(far.empty());
    for (const FrontierGoal& f : far) {
        EXPECT_DOUBLE_EQ(f.radius, 1.5);
        EXPECT_LT(f.pose.translation().x(), 2.8 - 0.3);
    }

    // Determinism, the log, and no layer -> no goal.
    const std::vector<Goal> again = protocolPolicy("nearest_frontier")->plan(input);
    ASSERT_EQ(again.size(), goals.size());
    for (std::size_t i = 0; i < goals.size(); ++i) {
        EXPECT_EQ(again[i].x, goals[i].x);
        EXPECT_EQ(again[i].yaw, goals[i].yaw);
    }
    CycleFeedback feedback;
    feedback.executed = 0;
    policy->onCycle(feedback);
    JsonValue parsed;
    ASSERT_TRUE(parseJson(policy->cycleJson(), parsed, &error)) << error;
    EXPECT_EQ(parsed.find("frontier_cells")->number, 120.0);
    EXPECT_NEAR(parsed.find("executed")->find("distance")->number, ranked[0].distance, 1e-4);
    ASSERT_TRUE(parseJson(policy->describeJson(), parsed, &error)) << error;
    PolicyInput bare = input;
    bare.extra = nullptr;
    EXPECT_TRUE(policy->plan(bare).empty());
    SimConfig sim = protocolSimConfig();
    PolicyOptions options;
    options.config = &sim;
    options.params["radius"] = "2";
    EXPECT_EQ(makePolicy("nearest_frontier", options, &error), nullptr);
}

TEST(HelixSimBaselines, FuelStyleTakesTheBestCoverageAndRanksByTime) {
    const BoxWorld world;
    const std::unique_ptr<Policy> policy = protocolPolicy("fuel_style");
    FuelStylePolicy* fuel = dynamic_cast<FuelStylePolicy*>(policy.get());
    ASSERT_NE(fuel, nullptr);
    EXPECT_EQ(policy->name(), "fuel_style");
    EXPECT_EQ(fuel->config().min_coverage, 5);

    PolicyInput input = world.input();
    input.pose = makeRobot(1.0, 0.8, 0.4);
    const std::vector<Goal> goals = policy->plan(input);
    const std::vector<FrontierGoal>& ranked = fuel->lastGoals();
    ASSERT_GE(goals.size(), 2u);
    ASSERT_EQ(goals.size(), ranked.size());

    HelixPolicyConfig helix;
    std::string error;
    ASSERT_TRUE(loadHelixPolicyConfig(protocolSimConfig(), "helix_full", helix, &error)) << error;
    const hesfm::HelixPlanner planner(helix.planner);
    const std::vector<hesfm::HelixCluster> clusters =
        planner.clusterFrontiers(world.map, &world.occupancy, 1.2);

    for (std::size_t i = 0; i < goals.size(); ++i) {
        const Goal& g = goals[i];
        const FrontierGoal& f = ranked[i];
        const hesfm::HelixCluster& cluster = clusters[static_cast<std::size_t>(f.cluster)];
        const Eigen::Vector3d position(g.x, g.y, g.z);
        EXPECT_EQ(g.type, "frontier");
        EXPECT_TRUE(planner.utility().viewpointValid(world.map, &world.occupancy, position));
        EXPECT_NEAR(goalYawError(g, cluster.centroid), 0.0, 1e-9);
        // Coverage: at least the minimum, never more than the cluster, and the
        // largest among the valid ring samples (recomputed here).
        EXPECT_GE(f.coverage, 5);
        EXPECT_LE(f.coverage, static_cast<int>(cluster.members.size()));
        EXPECT_EQ(f.coverage, fuel->coverage(world.occupancy, f.pose, cluster.members));
        int best = 0;
        for (double radius : {1.0, 1.5, 2.0}) {
            for (const Eigen::Isometry3d& pose :
                 hesfm::HelixPlanner::ringViewpoints(cluster.centroid, radius, 1.2, 12)) {
                if (planner.utility().viewpointValid(world.map, &world.occupancy,
                                                     pose.translation())) {
                    best = std::max(best, fuel->coverage(world.occupancy, pose, cluster.members));
                }
            }
        }
        EXPECT_EQ(f.coverage, best);
        // Time cost: the slower of flying and turning.
        const double distance = std::hypot(g.x - 1.0, g.y - 0.8);
        const double turn = std::fabs(wrapAngle(g.yaw - 0.4));
        EXPECT_NEAR(f.cost, std::max(distance / 0.5, turn / 0.6), 1e-9);
        EXPECT_DOUBLE_EQ(g.score, -f.cost);
        if (i > 0) {
            EXPECT_GE(f.cost, ranked[i - 1].cost);  // smallest time first
        }
    }

    // Coverage geometry. A viewpoint 3 m in front of the opening sees all of
    // a cluster's frontier voxels; turned away it sees none; behind a wall of
    // occupied voxels it sees none either. From 1 m the top voxels are above
    // the frustum (the camera looks down 20 deg and sees 9 deg up).
    const hesfm::HelixCluster& cluster = clusters[0];
    const Eigen::Vector3d front(cluster.centroid.x() - 3.0, cluster.centroid.y(), 1.2);
    const Eigen::Isometry3d close =
        makeBodyPose(cluster.centroid.x() - 1.0, cluster.centroid.y(), 1.2, 0.0);
    const int from_close = fuel->coverage(world.occupancy, close, cluster.members);
    EXPECT_GT(from_close, 0);
    EXPECT_LT(from_close, static_cast<int>(cluster.members.size()));
    const Eigen::Isometry3d facing = makeBodyPose(front.x(), front.y(), 1.2, 0.0);
    const Eigen::Isometry3d away = makeBodyPose(front.x(), front.y(), 1.2, kPi);
    EXPECT_EQ(fuel->coverage(world.occupancy, facing, cluster.members),
              static_cast<int>(cluster.members.size()));
    EXPECT_EQ(fuel->coverage(world.occupancy, away, cluster.members), 0);
    hesfm::HelixOccupancy walled = world.occupancy;
    for (double y = 0.05; y < 3.0; y += 0.1) {
        for (double z = 0.05; z < 2.4; z += 0.1) {
            for (int k = 0; k < 4; ++k) {
                walled.integrateRay(Eigen::Vector3d(3.35, y, z), Eigen::Vector3d(3.35, y, z), true);
            }
        }
    }
    ASSERT_TRUE(walled.isOccupied(Eigen::Vector3d(3.35, 1.55, 1.25)));
    EXPECT_EQ(fuel->coverage(walled, facing, cluster.members), 0);
    // Out of range: 5 m away.
    const Eigen::Isometry3d distant =
        makeBodyPose(cluster.centroid.x() - 5.0, cluster.centroid.y(), 1.2, 0.0);
    EXPECT_EQ(fuel->coverage(world.occupancy, distant, cluster.members), 0);

    // A minimum coverage nobody reaches leaves no goal.
    SimConfig sim = protocolSimConfig();
    PolicyOptions options;
    options.config = &sim;
    options.params["min_coverage"] = "100000";
    std::unique_ptr<Policy> strict = makePolicy("fuel_style", options, &error);
    ASSERT_NE(strict, nullptr) << error;
    EXPECT_TRUE(strict->plan(input).empty());
    options.params = {{"speed", "-1"}};
    EXPECT_EQ(makePolicy("fuel_style", options, &error), nullptr);
    options.params = {{"tour", "1"}};
    EXPECT_EQ(makePolicy("fuel_style", options, &error), nullptr);

    // Determinism, the log, and no layer -> no goal.
    const std::vector<Goal> again = protocolPolicy("fuel_style")->plan(input);
    ASSERT_EQ(again.size(), goals.size());
    for (std::size_t i = 0; i < goals.size(); ++i) {
        EXPECT_EQ(again[i].x, goals[i].x);
        EXPECT_EQ(again[i].score, goals[i].score);
    }
    CycleFeedback feedback;
    feedback.executed = 0;
    policy->onCycle(feedback);
    JsonValue parsed;
    ASSERT_TRUE(parseJson(policy->cycleJson(), parsed, &error)) << error;
    EXPECT_EQ(parsed.find("executed")->find("coverage")->number,
              static_cast<double>(ranked[0].coverage));
    ASSERT_TRUE(parseJson(policy->describeJson(), parsed, &error)) << error;
    PolicyInput bare = input;
    bare.extra = nullptr;
    EXPECT_TRUE(policy->plan(bare).empty());
}

// Amendment A9: nearest_frontier gets the knobs of the equal tuning round:
// ranking=centroid|viewpoint and radii=r1:r2:... (default: centroid with
// (1.0, 1.5, 0.5), the behaviour before).
TEST(HelixSimBaselines, NearestFrontierRankingAndRadiiAreSettable) {
    // ---- parsing ----
    std::vector<double> radii = {9.0};
    EXPECT_TRUE(parseRadii("0.5:1.0:1.5", radii));
    EXPECT_EQ(radii, (std::vector<double>{0.5, 1.0, 1.5}));
    EXPECT_TRUE(parseRadii("2", radii));
    EXPECT_EQ(radii, (std::vector<double>{2.0}));
    EXPECT_TRUE(parseRadii("1.0:1.5:0.5:2.0", radii));
    EXPECT_EQ(radii.size(), 4u);
    for (const char* bad : {"", ":", "1.0:", ":1.0", "1.0::2.0", "0", "-1", "a", "1.0;2.0",
                            "1.0,2.0", "nan", "inf", "1.0:-0.5", "1e-9", "0.049", " 1.0",
                            "1.0 ", "1.0: 2.0"}) {
        EXPECT_FALSE(parseRadii(bad, radii)) << bad;
    }
    EXPECT_EQ(radii.size(), 4u);  // a bad list leaves the radii alone
    EXPECT_TRUE(parseRadii("0.05", radii));  // the smallest ring: one map voxel
    EXPECT_EQ(radii, (std::vector<double>{kMinFrontierRadius}));
    EXPECT_TRUE(parseRadii("1.0:1.5:0.5:2.0", radii));
    FrontierRanking ranking = FrontierRanking::CENTROID;
    EXPECT_TRUE(parseFrontierRanking("viewpoint", ranking));
    EXPECT_EQ(ranking, FrontierRanking::VIEWPOINT);
    EXPECT_TRUE(parseFrontierRanking("centroid", ranking));
    EXPECT_EQ(ranking, FrontierRanking::CENTROID);
    EXPECT_FALSE(parseFrontierRanking("Viewpoint", ranking));
    EXPECT_FALSE(parseFrontierRanking("", ranking));
    EXPECT_STREQ(frontierRankingName(FrontierRanking::VIEWPOINT), "viewpoint");
    EXPECT_STREQ(frontierRankingName(FrontierRanking::CENTROID), "centroid");

    // ---- the factory ----
    SimConfig sim = protocolSimConfig();
    const auto make = [&](const std::map<std::string, std::string>& params, std::string* error) {
        PolicyOptions options;
        options.config = &sim;
        options.params = params;
        return makePolicy("nearest_frontier", options, error);
    };
    std::string error;
    const std::unique_ptr<Policy> by_centroid = make({}, &error);
    ASSERT_NE(by_centroid, nullptr) << error;
    const std::unique_ptr<Policy> by_viewpoint = make({{"ranking", "viewpoint"}}, &error);
    ASSERT_NE(by_viewpoint, nullptr) << error;
    const std::unique_ptr<Policy> reordered =
        make({{"ranking", "viewpoint"}, {"radii", "0.5:1.0:1.5"}}, &error);
    ASSERT_NE(reordered, nullptr) << error;
    const auto* c = dynamic_cast<const NearestFrontierPolicy*>(by_centroid.get());
    const auto* v = dynamic_cast<const NearestFrontierPolicy*>(by_viewpoint.get());
    const auto* r = dynamic_cast<const NearestFrontierPolicy*>(reordered.get());
    ASSERT_TRUE(c != nullptr && v != nullptr && r != nullptr);
    EXPECT_EQ(c->config().ranking, FrontierRanking::CENTROID);
    EXPECT_EQ(c->config().radii, (std::vector<double>{1.0, 1.5, 0.5}));
    EXPECT_EQ(v->config().ranking, FrontierRanking::VIEWPOINT);
    EXPECT_EQ(v->config().radii, (std::vector<double>{1.0, 1.5, 0.5}));
    EXPECT_EQ(r->config().radii, (std::vector<double>{0.5, 1.0, 1.5}));
    EXPECT_EQ(make({{"ranking", "nearest"}}, &error), nullptr);
    EXPECT_NE(error.find("ranking"), std::string::npos);
    EXPECT_EQ(make({{"radii", "1:-2"}}, &error), nullptr);
    EXPECT_EQ(make({{"radius", "1"}}, &error), nullptr);  // a typo must not pass

    // ---- the two rankings in the box world ----
    const BoxWorld world;
    PolicyInput input = world.input();
    input.pose = makeRobot(1.0, 0.8, 0.0);
    by_centroid->plan(input);
    by_viewpoint->plan(input);
    const std::vector<FrontierGoal>& gc = c->lastGoals();
    const std::vector<FrontierGoal>& gv = v->lastGoals();
    ASSERT_GE(gc.size(), 2u);
    ASSERT_EQ(gc.size(), gv.size());
    std::map<int, Eigen::Vector3d> viewpoint_of;
    for (std::size_t i = 0; i < gc.size(); ++i) {
        const FrontierGoal& f = gc[i];
        // Centroid ranking: the key is robot -> centroid.
        EXPECT_NEAR(f.cost, std::hypot(f.centroid.x() - 1.0, f.centroid.y() - 0.8), 1e-12);
        EXPECT_DOUBLE_EQ(f.cost, f.distance);
        if (i > 0) {
            EXPECT_GE(f.cost, gc[i - 1].cost);
        }
        viewpoint_of[f.cluster] = f.pose.translation();
    }
    for (std::size_t i = 0; i < gv.size(); ++i) {
        const FrontierGoal& f = gv[i];
        // Viewpoint ranking: the key is robot -> the viewpoint it flies to;
        // the clusters and their viewpoints are the same.
        EXPECT_NEAR(f.cost,
                    std::hypot(f.pose.translation().x() - 1.0, f.pose.translation().y() - 0.8),
                    1e-12);
        EXPECT_NEAR(f.distance, std::hypot(f.centroid.x() - 1.0, f.centroid.y() - 0.8), 1e-12);
        ASSERT_EQ(viewpoint_of.count(f.cluster), 1u);
        EXPECT_LT((viewpoint_of[f.cluster] - f.pose.translation()).norm(), 1e-12);
        if (i > 0) {
            EXPECT_GE(f.cost, gv[i - 1].cost);
        }
    }

    // ---- the radii are tried in the given order ----
    reordered->plan(input);
    HelixPolicyConfig helix;
    ASSERT_TRUE(loadHelixPolicyConfig(sim, "helix_full", helix, &error)) << error;
    const hesfm::HelixPlanner planner(helix.planner);
    const std::vector<double> order = {0.5, 1.0, 1.5};
    ASSERT_FALSE(r->lastGoals().empty());
    for (const FrontierGoal& f : r->lastGoals()) {
        const auto at = std::find(order.begin(), order.end(), f.radius);
        ASSERT_NE(at, order.end());
        EXPECT_NEAR(std::hypot(f.pose.translation().x() - f.centroid.x(),
                               f.pose.translation().y() - f.centroid.y()),
                    f.radius, 1e-9);
        for (auto earlier = order.begin(); earlier != at; ++earlier) {
            for (const Eigen::Isometry3d& pose :
                 hesfm::HelixPlanner::ringViewpoints(f.centroid, *earlier, 1.2, 12)) {
                EXPECT_FALSE(planner.utility().viewpointValid(world.map, &world.occupancy,
                                                              pose.translation()));
            }
        }
    }

    // ---- the result records both ----
    JsonValue parsed;
    ASSERT_TRUE(parseJson(reordered->describeJson(), parsed, &error)) << error;
    EXPECT_EQ(parsed.find("ranking_mode")->string, "viewpoint");
    ASSERT_EQ(parsed.find("radii")->size(), 3u);
    EXPECT_DOUBLE_EQ(parsed.find("radii")->numberAt(0), 0.5);
    ASSERT_TRUE(parseJson(by_centroid->describeJson(), parsed, &error)) << error;
    EXPECT_EQ(parsed.find("ranking_mode")->string, "centroid");
    EXPECT_EQ(parsed.find("ranking")->string,
              "distance robot to cluster centroid, nearest first");  // as before
    EXPECT_DOUBLE_EQ(parsed.find("radii")->numberAt(2), 0.5);
    // The effective radii are recorded unrounded; a value in mm keeps the text
    // of before (results of the old behaviour compare equal, type included).
    const std::unique_ptr<Policy> fine = make({{"radii", "0.0525:1.25"}}, &error);
    ASSERT_NE(fine, nullptr) << error;
    ASSERT_TRUE(parseJson(fine->describeJson(), parsed, &error)) << error;
    EXPECT_DOUBLE_EQ(parsed.find("radii")->numberAt(0), 0.0525);
    EXPECT_DOUBLE_EQ(parsed.find("radii")->numberAt(1), 1.25);
    EXPECT_NE(fine->describeJson().find("\"radii\": [0.0525, 1.250]"), std::string::npos);
    EXPECT_NE(by_centroid->describeJson().find("\"radii\": [1.000, 1.500, 0.500]"),
              std::string::npos);
}

// fuel_style keeps min_coverage, speed and yaw_rate. yaw_rate = 100 rad/s
// makes the turn free: the time cost is the flight time (a turn of at most
// pi costs 0.031 s, the flight time of 1.6 cm).
TEST(HelixSimBaselines, FuelStyleYawRate100MakesTheTurnFree) {
    SimConfig sim = protocolSimConfig();
    PolicyOptions options;
    options.config = &sim;
    options.params = {{"yaw_rate", "100"}, {"min_coverage", "15"}};
    std::string error;
    const std::unique_ptr<Policy> free_turn = makePolicy("fuel_style", options, &error);
    ASSERT_NE(free_turn, nullptr) << error;
    const auto* fuel = dynamic_cast<const FuelStylePolicy*>(free_turn.get());
    ASSERT_NE(fuel, nullptr);
    EXPECT_DOUBLE_EQ(fuel->config().yaw_rate, 100.0);
    EXPECT_EQ(fuel->config().min_coverage, 15);
    const std::unique_ptr<Policy> charged = protocolPolicy("fuel_style");
    const auto* fuel0 = dynamic_cast<const FuelStylePolicy*>(charged.get());

    const BoxWorld world;
    PolicyInput input = world.input();
    input.pose = makeRobot(1.0, 0.8, kPi);  // the back to the opening: long turns
    free_turn->plan(input);
    charged->plan(input);
    ASSERT_FALSE(fuel->lastGoals().empty());
    for (std::size_t i = 0; i < fuel->lastGoals().size(); ++i) {
        const FrontierGoal& f = fuel->lastGoals()[i];
        const double distance =
            std::hypot(f.pose.translation().x() - 1.0, f.pose.translation().y() - 0.8);
        ASSERT_GT(distance, 0.5 * kPi / 100.0);
        EXPECT_NEAR(f.cost, distance / 0.5, 1e-12);  // the flight time alone
        EXPECT_GE(f.coverage, 15);
        if (i > 0) {
            EXPECT_GE(f.cost, fuel->lastGoals()[i - 1].cost);
        }
    }
    // With the executor's 0.6 rad/s some goal is bound by its turn.
    int turn_bound = 0;
    for (const FrontierGoal& f : fuel0->lastGoals()) {
        const double distance =
            std::hypot(f.pose.translation().x() - 1.0, f.pose.translation().y() - 0.8);
        turn_bound += f.cost > distance / 0.5 + 1e-9 ? 1 : 0;
    }
    EXPECT_GT(turn_bound, 0);
    JsonValue parsed;
    ASSERT_TRUE(parseJson(free_turn->describeJson(), parsed, &error)) << error;
    EXPECT_DOUBLE_EQ(parsed.find("yaw_rate")->number, 100.0);
    EXPECT_DOUBLE_EQ(parsed.find("min_coverage")->number, 15.0);
}

// nearest_frontier and fuel_style keep the same memory as HELIX: the same
// class, the same two parameters, the same two rules.
TEST(HelixSimBaselines, TargetMemoryIsTheOneOfHelix) {
    const BoxWorld world;
    for (const char* name : {"nearest_frontier", "fuel_style"}) {
        SCOPED_TRACE(name);
        SimConfig config;
        const std::unique_ptr<Policy> policy = protocolPolicy(name, &config);
        const NearestFrontierPolicy* nearest = dynamic_cast<NearestFrontierPolicy*>(policy.get());
        const FuelStylePolicy* fuel = dynamic_cast<FuelStylePolicy*>(policy.get());
        const auto memory = [&]() -> const hesfm::HelixTargetMemory& {
            return nearest != nullptr ? nearest->targetMemory() : fuel->targetMemory();
        };
        const auto lastTargets = [&]() {
            return targetsOf(nearest != nullptr ? nearest->lastGoals() : fuel->lastGoals());
        };
        EXPECT_DOUBLE_EQ(memory().radius(), config.target_memory_radius);
        EXPECT_EQ(memory().maxAttempts(), config.target_memory_max_attempts);
        HelixPolicyConfig helix;
        std::string error;
        ASSERT_TRUE(loadHelixPolicyConfig(config, "helix_full", helix, &error)) << error;
        EXPECT_DOUBLE_EQ(memory().radius(), helix.planner.target_memory_radius);
        EXPECT_EQ(memory().maxAttempts(), helix.planner.target_max_attempts);
        const std::vector<hesfm::HelixCluster> clusters =
            hesfm::HelixPlanner(helix.planner).clusterFrontiers(world.map, &world.occupancy, 1.2);

        PolicyInput input = world.input();
        input.pose = makeRobot(1.0, 0.8, 0.4);
        const std::vector<Goal> first = policy->plan(input);
        const std::vector<Eigen::Vector3d> targets = lastTargets();
        int pick[3];
        ASSERT_TRUE(pickApart(targets, 0.6, pick)) << first.size() << " goals";
        const Eigen::Vector3d refused = targets[static_cast<std::size_t>(pick[0])];
        const Eigen::Vector3d unreachable = targets[static_cast<std::size_t>(pick[1])];
        const Eigen::Vector3d attempted = targets[static_cast<std::size_t>(pick[2])];

        // One goal not navigable, one unreachable, the last one executed.
        policy->onCycle(verdicts(
            verdictList(pick[2] + 1, {{pick[0], "not_navigable"}, {pick[2], ""}})));
        EXPECT_TRUE(memory().blocked(refused));
        EXPECT_EQ(memory().attempts(refused), 0);
        EXPECT_FALSE(memory().blocked(unreachable));
        EXPECT_EQ(memory().attempts(attempted), 1);
        EXPECT_FALSE(memory().blocked(attempted));
        EXPECT_EQ(memory().size(), 2u);

        policy->plan(input);
        const std::vector<Eigen::Vector3d> second = lastTargets();
        expectSameTargets(second, sortedTargets(targets, &memory()));
        EXPECT_LT(second.size(), first.size());
        EXPECT_EQ(goalLookingAt(second, refused), -1);
        ASSERT_GE(goalLookingAt(second, unreachable), 0);
        const int attempted_again = goalLookingAt(second, attempted);
        ASSERT_GE(attempted_again, 0);
        const std::size_t blocked_2 = countBlocked(clusters, memory());
        EXPECT_GE(blocked_2, 1u);
        policy->onCycle(verdicts(verdictList(attempted_again + 1, {{attempted_again, "stall"}})));
        EXPECT_TRUE(memory().blocked(attempted));
        JsonValue parsed;
        ASSERT_TRUE(parseJson(policy->cycleJson(), parsed, &error)) << error;
        EXPECT_EQ(parsed.find("blocked_clusters")->number, static_cast<double>(blocked_2));
        EXPECT_EQ(parsed.find("target_memory")->find("blocked")->number, 2.0);

        policy->plan(input);
        const std::vector<Eigen::Vector3d> third = lastTargets();
        expectSameTargets(third, sortedTargets(targets, &memory()));
        EXPECT_LT(third.size(), second.size());
        EXPECT_EQ(goalLookingAt(third, refused), -1);
        EXPECT_EQ(goalLookingAt(third, attempted), -1);
        EXPECT_GE(goalLookingAt(third, unreachable), 0);
        const std::size_t blocked_3 = countBlocked(clusters, memory());
        ASSERT_TRUE(parseJson(policy->cycleJson(), parsed, &error)) << error;
        EXPECT_EQ(parsed.find("blocked_clusters")->number, static_cast<double>(blocked_3));
        ASSERT_TRUE(parseJson(policy->describeJson(), parsed, &error)) << error;
        EXPECT_DOUBLE_EQ(parsed.find("target_memory")->find("radius")->number, 0.5);
        EXPECT_EQ(parsed.find("target_memory")->find("max_attempts")->number, 2.0);
        EXPECT_EQ(parsed.find("target_memory")->find("blocked_clusters")->number,
                  static_cast<double>(blocked_2 + blocked_3));

        // The simulator's values reach the baseline ...
        SimConfig sim = protocolSimConfig();
        sim.target_memory_radius = 0.8;
        sim.target_memory_max_attempts = 1;
        PolicyOptions options;
        options.config = &sim;
        std::unique_ptr<Policy> strict = makePolicy(name, options, &error);
        ASSERT_NE(strict, nullptr) << error;
        const NearestFrontierPolicy* strict_nearest =
            dynamic_cast<NearestFrontierPolicy*>(strict.get());
        const FuelStylePolicy* strict_fuel = dynamic_cast<FuelStylePolicy*>(strict.get());
        const hesfm::HelixTargetMemory& strict_memory =
            strict_nearest != nullptr ? strict_nearest->targetMemory() : strict_fuel->targetMemory();
        EXPECT_DOUBLE_EQ(strict_memory.radius(), 0.8);
        EXPECT_EQ(strict_memory.maxAttempts(), 1);
        strict->plan(input);
        strict->onCycle(verdicts({""}));  // one attempt is enough now
        EXPECT_TRUE(strict_memory.blocked(targets[0]));

        // ... and so does the planner override that switches the memory off.
        const std::unique_ptr<Policy> off =
            protocolPolicy(name, nullptr, {{"target_max_attempts", "0"}});
        const std::vector<Goal> off_first = off->plan(input);
        off->onCycle(verdicts({"not_navigable", "stall", ""}));
        off->onCycle(verdicts({"not_navigable", "stall", ""}));
        const std::vector<Goal> off_again = off->plan(input);
        ASSERT_EQ(off_again.size(), first.size());
        ASSERT_EQ(off_first.size(), first.size());
        for (std::size_t i = 0; i < first.size(); ++i) {
            EXPECT_EQ(off_again[i].x, first[i].x);
            EXPECT_EQ(off_again[i].yaw, first[i].yaw);
        }
    }
}

TEST(HelixSimBaselines, AnEpisodeWithEveryPolicyRunsAndIsDeterministic) {
    const ObjectRoomFixture fx;
    ExecutorConfig exec;
    exec.wall_clock_cap_s = 0.0;
    exec.budget_steps = 3;
    exec.budget_path = 3.0;
    const RobotPose start = makeRobot(-0.8, 0.2, 0.3);
    for (const char* name : {"helix_full", "helix_surface", "entropy_ig", "nearest_frontier",
                             "fuel_style"}) {
        std::vector<std::string> cycles[2];
        std::string result[2], layers_json[2], described[2];
        for (int repeat = 0; repeat < 2; ++repeat) {
            std::unique_ptr<Policy> policy = protocolPolicy(name);
            SimLayers layers(testLayersConfig(0.0125), 31, &fx.room);
            const ExecutorRun run =
                runExecutor(fx, exec, *policy, start, 1, 2, nullptr, nullptr, &layers);
            cycles[repeat] = run.cycles;
            result[repeat] = resultJson(run.result);
            layers_json[repeat] = layers.resultJson();
            described[repeat] = policy->describeJson();
            EXPECT_GE(run.stats.steps, 1) << name;
            ASSERT_FALSE(run.cycles.empty()) << name;
            // Every cycle line is JSON and carries the policy and the layers.
            for (const std::string& line : run.cycles) {
                JsonValue parsed;
                std::string error;
                ASSERT_TRUE(parseJson(line, parsed, &error)) << name << ": " << error;
                EXPECT_NE(parsed.find("policy"), nullptr) << name;
                EXPECT_NE(parsed.find("layers"), nullptr) << name;
            }
        }
        EXPECT_EQ(cycles[0], cycles[1]) << name;
        EXPECT_EQ(result[0], result[1]) << name;
        EXPECT_EQ(layers_json[0], layers_json[1]) << name;
        EXPECT_EQ(described[0], described[1]) << name;
    }
}

// =============================================================================
// Evidence bank (M2)
// =============================================================================

namespace {

/// One stored view of a test bank.
struct TestView {
    Eigen::Vector3d dir = Eigen::Vector3d::UnitX();  ///< camera -> vertex
    double range = 1.0;                              ///< [m]
    std::array<uint8_t, 4> cls{{0, 1, 2, 3}};
    std::array<float, 4> alpha{{10.0f, 4.0f, 2.0f, 1.5f}};
    float resid = 33.0f;
};

/// A bank file in the layout of scripts/benchmark/helix_sim_bank.py.
std::string makeBankBytes(const std::vector<std::vector<TestView>>& views,
                          uint32_t version = 1, uint32_t classes = 37, uint32_t slots = 8,
                          uint32_t top = 4, const char* magic = "HXBK") {
    const std::size_t n = views.size();
    std::string s(magic, 4);
    put<uint32_t>(s, version);
    put<uint32_t>(s, static_cast<uint32_t>(n));
    put<uint32_t>(s, classes);
    put<uint32_t>(s, slots);
    put<uint32_t>(s, top);
    for (const auto& v : views) {
        put<uint8_t>(s, static_cast<uint8_t>(v.size()));
    }
    for (const auto& v : views) {
        for (uint32_t k = 0; k < slots; ++k) {
            for (int a = 0; a < 3; ++a) {
                const double value = k < v.size() ? v[k].dir.normalized()[a] * 127.0 : 0.0;
                put<int8_t>(s, static_cast<int8_t>(std::lround(value)));
            }
        }
    }
    for (const auto& v : views) {
        for (uint32_t k = 0; k < slots; ++k) {
            put<uint16_t>(s, k < v.size() ? static_cast<uint16_t>(std::lround(v[k].range * 1000.0))
                                          : static_cast<uint16_t>(0));
        }
    }
    for (const auto& v : views) {
        for (uint32_t k = 0; k < slots; ++k) {
            for (uint32_t t = 0; t < top; ++t) {
                put<uint8_t>(s, k < v.size() && t < 4 ? v[k].cls[t] : static_cast<uint8_t>(0));
            }
        }
    }
    for (const auto& v : views) {
        for (uint32_t k = 0; k < slots; ++k) {
            for (uint32_t t = 0; t < top; ++t) {
                put<float>(s, k < v.size() && t < 4 ? v[k].alpha[t] : 0.0f);
            }
        }
    }
    for (const auto& v : views) {
        for (uint32_t k = 0; k < slots; ++k) {
            put<float>(s, k < v.size() ? v[k].resid : 0.0f);
        }
    }
    return s;
}

TestView makeView(const Eigen::Vector3d& dir, double range, uint8_t top_class, float top_alpha,
                  float resid = 33.0f) {
    TestView v;
    v.dir = dir;
    v.range = range;
    v.cls = {{top_class, static_cast<uint8_t>((top_class + 1) % 37),
              static_cast<uint8_t>((top_class + 2) % 37),
              static_cast<uint8_t>((top_class + 3) % 37)}};
    v.alpha = {{top_alpha, 3.0f, 2.0f, 1.25f}};
    v.resid = resid;
    return v;
}

BankQuery makeQuery(const std::array<int32_t, 3>& vertices, const std::array<float, 3>& weights,
                    const Eigen::Vector3d& dir, double range) {
    BankQuery q;
    q.vertices = vertices;
    q.weights = weights;
    q.view_dir = dir.normalized().cast<float>();
    q.range = static_cast<float>(range);
    return q;
}

int argMax(const std::vector<float>& alpha) {
    return static_cast<int>(std::max_element(alpha.begin(), alpha.end()) - alpha.begin());
}

}  // namespace

TEST(HelixSimBank, Sha256KnownVectors) {
    EXPECT_EQ(sha256Hex(nullptr, 0),
              "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    const std::string abc = "abc";
    EXPECT_EQ(sha256Hex(reinterpret_cast<const uint8_t*>(abc.data()), abc.size()),
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    // 56 bytes: the padding needs a second block.
    const std::string two = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    EXPECT_EQ(sha256Hex(reinterpret_cast<const uint8_t*>(two.data()), two.size()),
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    const std::string million(1000000, 'a');
    EXPECT_EQ(sha256Hex(reinterpret_cast<const uint8_t*>(million.data()), million.size()),
              "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

TEST(HelixSimBank, LoaderValidatesTheHeader) {
    TempDir tmp;
    ASSERT_FALSE(tmp.path.empty());
    const std::vector<std::vector<TestView>> views = {
        {makeView(Eigen::Vector3d::UnitX(), 1.0, 5, 20.0f)}, {}, {}, {}};
    const std::string good = makeBankBytes(views);
    EXPECT_EQ(good.size(), 24u + 233u * 4u);
    EXPECT_EQ(bankFileSize(4), good.size());
    EXPECT_EQ(bankFileSize(136769), 31867201u);  // scene0019_00

    const std::string path = tmp.path + "/a.bank";
    std::string error;
    EvidenceBank bank;

    writeText(path, good);
    ASSERT_TRUE(bank.load(path, 4, &error)) << error;
    EXPECT_EQ(bank.numVertices(), 4u);
    EXPECT_EQ(bank.numClasses(), 37);
    EXPECT_EQ(bank.numSlots(), 8);
    EXPECT_EQ(bank.numTop(), 4);
    EXPECT_EQ(bank.numVerticesWithView(), 1u);
    EXPECT_EQ(bank.fileBytes(), good.size());
    EXPECT_EQ(bank.sha256(),
              sha256Hex(reinterpret_cast<const uint8_t*>(good.data()), good.size()));
    EXPECT_EQ(bank.count(0), 1);
    EXPECT_EQ(bank.count(1), 0);
    EXPECT_EQ(bank.count(-1), 0);
    EXPECT_EQ(bank.count(4), 0);
    EXPECT_TRUE(bank.load(path, 0, &error));  // 0 = do not check N

    const auto expectError = [&](const std::string& bytes, std::size_t expected_vertices,
                                 const std::string& needle) {
        writeText(path, bytes);
        EvidenceBank b;
        std::string e;
        EXPECT_FALSE(b.load(path, expected_vertices, &e)) << needle;
        EXPECT_NE(e.find(needle), std::string::npos) << e;
    };
    expectError(makeBankBytes(views, 1, 37, 8, 4, "HXBX"), 4, "magic");
    expectError(makeBankBytes(views, 2), 4, "version 2");
    expectError(good, 5, "the mesh has 5");
    expectError(makeBankBytes(views, 1, 36), 4, "C = 36");
    expectError(makeBankBytes(views, 1, 37, 4), 4, "K = 4");
    expectError(makeBankBytes(views, 1, 37, 8, 2), 4, "T = 2");
    expectError(good.substr(0, good.size() - 1), 4, "file size");
    expectError(good + "x", 4, "file size");
    expectError(good.substr(0, 10), 4, "header");
    {
        std::string bad = good;
        bad[24] = 9;  // count[0] > K
        expectError(bad, 4, "more than K");
    }
    EvidenceBank missing;
    EXPECT_FALSE(missing.load(tmp.path + "/none.bank", 4, &error));
    EXPECT_NE(error.find("cannot open"), std::string::npos);
}

TEST(HelixSimBank, SlotIsTheNearestStoredDirection) {
    TempDir tmp;
    const Eigen::Vector3d east(1, 0, -0.3), north(0, 1, -0.3), west(-1, 0, -0.3);
    const std::vector<std::vector<TestView>> views = {
        {makeView(east, 1.0, 5, 20.0f), makeView(north, 2.0, 6, 20.0f),
         makeView(west, 3.0, 7, 20.0f)}};
    writeText(tmp.path + "/a.bank", makeBankBytes(views));
    EvidenceBank bank;
    std::string error;
    ASSERT_TRUE(bank.load(tmp.path + "/a.bank", 1, &error)) << error;

    std::vector<float> alpha(37);
    const std::array<int32_t, 3> tri{{0, 0, 0}};
    const std::array<float, 3> w{{1.0f, 0.0f, 0.0f}};

    // Looking along +y: slot 1, although slot 0 has the closer range.
    BankSample s = bank.lookup(makeQuery(tri, w, Eigen::Vector3d(0.1, 1, -0.3), 1.0), alpha.data());
    EXPECT_TRUE(s.found);
    EXPECT_EQ(s.slot, 1);
    EXPECT_EQ(s.vertex_rank, 0);
    EXPECT_EQ(argMax(alpha), 6);
    EXPECT_NEAR(s.range_gap_m, 1.0, 1e-6);
    const double expected_angle =
        std::acos(bank.direction(0, 1).dot(Eigen::Vector3d(0.1, 1, -0.3).normalized())) / kDeg;
    EXPECT_NEAR(s.angle_deg, expected_angle, 1e-5);  // the query direction is a float
    EXPECT_LT(s.angle_deg, 7.0);

    s = bank.lookup(makeQuery(tri, w, Eigen::Vector3d(-1, 0.2, -0.3), 9.0), alpha.data());
    EXPECT_EQ(s.slot, 2);
    EXPECT_EQ(argMax(alpha), 7);

    s = bank.lookup(makeQuery(tri, w, Eigen::Vector3d(1, -0.4, 0.0), 9.0), alpha.data());
    EXPECT_EQ(s.slot, 0);
    EXPECT_EQ(argMax(alpha), 5);

    // Exactly the stored direction: no angular gap beyond the int8 rounding.
    s = bank.lookup(makeQuery(tri, w, bank.direction(0, 0), 1.0), alpha.data());
    EXPECT_EQ(s.slot, 0);
    EXPECT_NEAR(s.angle_deg, 0.0, 0.05);
    EXPECT_NEAR(s.range_gap_m, 0.0, 1e-6);
    // The stored direction is a unit vector within the int8 rounding of the input.
    EXPECT_NEAR(bank.direction(0, 0).norm(), 1.0, 1e-12);
    EXPECT_LT(std::acos(bank.direction(0, 0).dot(east.normalized())) / kDeg, 0.5);
    EXPECT_NEAR(bank.rangeMetres(0, 2), 3.0, 1e-9);
}

TEST(HelixSimBank, EqualDirectionsFallBackToTheNearerRange) {
    TempDir tmp;
    const Eigen::Vector3d d(0.6, 0.8, 0.0);
    const std::vector<std::vector<TestView>> views = {
        {makeView(d, 1.0, 5, 20.0f), makeView(d, 3.0, 6, 20.0f), makeView(d, 2.2, 7, 20.0f)}};
    writeText(tmp.path + "/a.bank", makeBankBytes(views));
    EvidenceBank bank;
    ASSERT_TRUE(bank.load(tmp.path + "/a.bank", 1));
    std::vector<float> alpha(37);
    const std::array<int32_t, 3> tri{{0, 0, 0}};
    const std::array<float, 3> w{{1.0f, 0.0f, 0.0f}};
    const Eigen::Vector3d look(0.5, 0.85, 0.1);

    BankSample s = bank.lookup(makeQuery(tri, w, look, 2.9), alpha.data());
    EXPECT_EQ(s.slot, 1);
    EXPECT_NEAR(s.range_gap_m, 0.1, 1e-6);
    s = bank.lookup(makeQuery(tri, w, look, 0.5), alpha.data());
    EXPECT_EQ(s.slot, 0);
    s = bank.lookup(makeQuery(tri, w, look, 2.3), alpha.data());
    EXPECT_EQ(s.slot, 2);
    EXPECT_EQ(argMax(alpha), 7);
    // Same direction and same range gap: the lower slot.
    writeText(tmp.path + "/b.bank",
              makeBankBytes({{makeView(d, 1.0, 5, 20.0f), makeView(d, 3.0, 6, 20.0f)}}));
    ASSERT_TRUE(bank.load(tmp.path + "/b.bank", 1));
    s = bank.lookup(makeQuery(tri, w, look, 2.0), alpha.data());
    EXPECT_EQ(s.slot, 0);
    EXPECT_NEAR(s.range_gap_m, 1.0, 1e-9);
}

TEST(HelixSimBank, AlphaKeepsTheStrengthOfTheNetwork) {
    TempDir tmp;
    TestView v;
    v.dir = Eigen::Vector3d(0, 0, -1);
    v.range = 1.5;
    v.cls = {{12, 0, 36, 7}};
    v.alpha = {{40.5f, 6.25f, 2.0f, 1.25f}};
    v.resid = 49.5f;  // 33 other classes at 1.5
    const std::vector<std::vector<TestView>> views = {{v}};
    writeText(tmp.path + "/a.bank", makeBankBytes(views));
    EvidenceBank bank;
    ASSERT_TRUE(bank.load(tmp.path + "/a.bank", 1));

    std::vector<float> alpha(37, -1.0f);
    bank.reconstruct(0, 0, alpha.data());
    double sum = 0.0;
    for (int c = 0; c < 37; ++c) {
        const float expected = c == 12 ? 40.5f : c == 0 ? 6.25f : c == 36 ? 2.0f
                                       : c == 7 ? 1.25f : 1.5f;
        EXPECT_FLOAT_EQ(alpha[c], expected) << c;
        EXPECT_GE(alpha[c], 1.0f);
        sum += alpha[c];
    }
    EXPECT_DOUBLE_EQ(sum, 99.5);                  // S = top-4 + residual
    EXPECT_DOUBLE_EQ(bank.strength(0, 0), 99.5);
    EXPECT_NEAR(37.0 / sum, 0.371859, 1e-6);      // vacuity C / S of the stored view

    // A residual that 33 does not divide: S is kept to float precision.
    TestView w = v;
    w.resid = 34.7f;
    writeText(tmp.path + "/b.bank", makeBankBytes({{w}}));
    ASSERT_TRUE(bank.load(tmp.path + "/b.bank", 1));
    const BankSample s = bank.lookup(
        makeQuery({{0, 0, 0}}, {{1.0f, 0.0f, 0.0f}}, Eigen::Vector3d(0, 0, -1), 1.5),
        alpha.data());
    EXPECT_TRUE(s.found);
    sum = 0.0;
    for (int c = 0; c < 37; ++c) {
        sum += alpha[c];
    }
    EXPECT_NEAR(sum, bank.strength(0, 0), 1e-4);
    EXPECT_NEAR(sum, 40.5 + 6.25 + 2.0 + 1.25 + 34.7, 1e-4);
}

TEST(HelixSimBank, FallsBackToTheOtherVerticesThenMisses) {
    TempDir tmp;
    const Eigen::Vector3d d(1, 0, 0);
    // Vertices 0 and 3 have no view; 1 and 2 have one.
    const std::vector<std::vector<TestView>> views = {
        {}, {makeView(d, 1.0, 5, 20.0f)}, {makeView(d, 1.0, 6, 20.0f)}, {}, {}};
    writeText(tmp.path + "/a.bank", makeBankBytes(views));
    EvidenceBank bank;
    ASSERT_TRUE(bank.load(tmp.path + "/a.bank", 5));
    std::vector<float> alpha(37);

    // Dominant vertex 1 has a view.
    BankSample s = bank.lookup(makeQuery({{0, 1, 2}}, {{0.2f, 0.5f, 0.3f}}, d, 1.0), alpha.data());
    EXPECT_TRUE(s.found);
    EXPECT_EQ(s.vertex, 1);
    EXPECT_EQ(s.vertex_rank, 0);
    // Dominant vertex 0 has none: the next by weight is vertex 2.
    s = bank.lookup(makeQuery({{0, 1, 2}}, {{0.5f, 0.2f, 0.3f}}, d, 1.0), alpha.data());
    EXPECT_TRUE(s.found);
    EXPECT_EQ(s.vertex, 2);
    EXPECT_EQ(s.vertex_rank, 1);
    EXPECT_EQ(argMax(alpha), 6);
    // Dominant 0 and second 3 have none: the last one, vertex 1.
    s = bank.lookup(makeQuery({{0, 3, 1}}, {{0.5f, 0.3f, 0.2f}}, d, 1.0), alpha.data());
    EXPECT_TRUE(s.found);
    EXPECT_EQ(s.vertex, 1);
    EXPECT_EQ(s.vertex_rank, 2);
    EXPECT_EQ(argMax(alpha), 5);
    // Equal weights: the lower corner is the dominant one.
    s = bank.lookup(makeQuery({{2, 1, 0}}, {{0.4f, 0.4f, 0.2f}}, d, 1.0), alpha.data());
    EXPECT_EQ(s.vertex, 2);
    EXPECT_EQ(s.vertex_rank, 0);

    // No vertex of the triangle has a view: vacuous alpha, a miss.
    std::fill(alpha.begin(), alpha.end(), -1.0f);
    s = bank.lookup(makeQuery({{0, 3, 4}}, {{0.5f, 0.3f, 0.2f}}, d, 1.0), alpha.data());
    EXPECT_FALSE(s.found);
    EXPECT_EQ(s.vertex, -1);
    for (int c = 0; c < 37; ++c) {
        EXPECT_FLOAT_EQ(alpha[c], 1.0f);
    }

    BankStats stats;
    BankSample hit;
    hit.found = true;
    hit.vertex_rank = 0;
    hit.angle_deg = 10.0;
    hit.range_gap_m = 0.2;
    stats.add(hit);
    hit.vertex_rank = 2;
    hit.angle_deg = 30.0;
    hit.range_gap_m = 0.4;
    stats.add(hit);
    stats.add(s);
    stats.add(s);
    EXPECT_EQ(stats.queries(), 4);
    EXPECT_EQ(stats.misses(), 2);
    EXPECT_EQ(stats.fallbacks(), 1);
    EXPECT_DOUBLE_EQ(stats.missRate(), 0.5);
    EXPECT_DOUBLE_EQ(stats.fallbackRate(), 0.25);
    EXPECT_DOUBLE_EQ(stats.meanAngleDeg(), 20.0);
    EXPECT_NEAR(stats.meanRangeGap(), 0.3, 1e-12);
    EXPECT_NEAR(stats.angleQuantileDeg(0.9), 30.0, 0.1);
    EXPECT_NEAR(stats.angleQuantileDeg(0.4), 10.0, 0.1);

    // The quantile of a uniform spread of gaps.
    BankStats uniform;
    for (int i = 0; i < 1000; ++i) {
        hit.angle_deg = 0.05 + 0.09 * i;  // 0.05 .. 89.96 degrees
        uniform.add(hit);
    }
    EXPECT_NEAR(uniform.angleQuantileDeg(0.9), 81.0, 0.15);
    EXPECT_NEAR(uniform.angleQuantileDeg(0.5), 45.0, 0.15);
    EXPECT_DOUBLE_EQ(BankStats().angleQuantileDeg(0.9), 0.0);
}

TEST(HelixSimBank, ModelFeedsARenderedFrame) {
    TempDir tmp;
    // Floor quad; the camera looks down from 1.2 m. Vertex 2 has no view.
    const Scene floor = makeFloor(3.0f);
    const Eigen::Vector3d down(0.0, 0.0, -1.0);
    const std::vector<std::vector<TestView>> views = {
        {makeView(down, 1.2, 1, 30.0f, 36.0f)}, {makeView(down, 1.2, 4, 30.0f, 36.0f)}, {},
        {makeView(down, 1.2, 9, 30.0f, 36.0f)}};
    const std::string path = tmp.path + "/floor.bank";
    const std::string bytes = makeBankBytes(views);
    writeText(path, bytes);
    const std::string digest =
        sha256Hex(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size());
    writeText(path + ".json", "{\"checkpoint_sha256\": \"c0ffee\", \"frame_step\": 10, "
                              "\"frames_used\": 3, \"bank_sha256\": \"" + digest + "\"}");

    SemanticModelConfig config;
    config.model = "bank";
    std::string error;
    EXPECT_EQ(makeSemanticModel(config, &error, &floor), nullptr);  // no bank file given
    EXPECT_NE(error.find("bank file"), std::string::npos);
    config.bank_path = path;
    EXPECT_EQ(makeSemanticModel(config, &error), nullptr);          // no scene
    EXPECT_NE(error.find("scene"), std::string::npos);
    Scene other = floor;
    other.vertices.push_back(Eigen::Vector3f(9.f, 9.f, 9.f));
    EXPECT_EQ(makeSemanticModel(config, &error, &other), nullptr);  // N differs from the mesh
    EXPECT_NE(error.find("the mesh has 5"), std::string::npos);
    config.bank_path = tmp.path + "/absent.bank";
    EXPECT_EQ(makeSemanticModel(config, &error, &floor), nullptr);
    config.bank_path = path;
    std::unique_ptr<SemanticModel> model = makeSemanticModel(config, &error, &floor);
    ASSERT_NE(model, nullptr) << error;
    EXPECT_EQ(model->name(), "bank");
    EXPECT_FALSE(model->isOracle());
    EXPECT_EQ(model->numClasses(), 37);

    Bvh bvh;
    bvh.build(floor.vertices, floor.faces);
    CameraModel camera;
    camera.mount_pitch_deg = 90.0;  // straight down
    const Renderer renderer(floor, bvh, camera);
    RenderedFrame frame;
    renderer.render(makeBodyPose(0.4, -0.3, 1.2, 0.0), noiseFree(), frame);
    ASSERT_GT(frame.returns.size(), 10000u);

    MapperFrame out;
    FrameBuildStats stats;
    buildMapperFrame(frame, *model, &floor, 0, 0.0, out, &stats);
    // Every return gets a semantic point: the model does not look at the labels.
    EXPECT_EQ(stats.no_semantic, 0);
    EXPECT_EQ(stats.semantic_points, stats.returns);
    ASSERT_EQ(out.alpha.size(), out.gt.size() * 37u);

    int from_fallback = 0;
    for (std::size_t i = 0; i < out.gt.size(); ++i) {
        const int32_t pixel = out.pixel[i];
        const float* a = &out.alpha[i * 37];
        const int best = static_cast<int>(std::max_element(a, a + 37) - a);
        // The dominant vertex gives the class, unless it is vertex 2 (no view).
        const int32_t vertex = frame.vertex[pixel];
        if (vertex == 2) {
            ++from_fallback;
            ASSERT_TRUE(best == 1 || best == 4 || best == 9);
        } else {
            ASSERT_EQ(best, vertex == 0 ? 1 : vertex == 1 ? 4 : 9) << pixel;
        }
        double sum = 0.0;
        for (int c = 0; c < 37; ++c) {
            ASSERT_GE(a[c], 1.0f);
            sum += a[c];
        }
        ASSERT_NEAR(sum, 30.0 + 3.0 + 2.0 + 1.25 + 36.0, 1e-3);
    }
    EXPECT_GT(from_fallback, 100);

    const BankModel* bank_model = dynamic_cast<const BankModel*>(model.get());
    ASSERT_NE(bank_model, nullptr);
    EXPECT_EQ(bank_model->stats().queries(), static_cast<long long>(out.gt.size()));
    EXPECT_EQ(bank_model->stats().misses(), 0);
    EXPECT_EQ(bank_model->stats().fallbacks(), from_fallback);
    EXPECT_GT(bank_model->stats().meanAngleDeg(), 1.0);   // off-nadir pixels
    EXPECT_LT(bank_model->stats().meanAngleDeg(), 45.0);
    EXPECT_EQ(bank_model->json_check, "match");
    EXPECT_EQ(bank_model->checkpoint_sha256, "c0ffee");
    EXPECT_EQ(bank_model->frame_step, 10);

    const std::string json = model->describeJson();
    JsonValue doc;
    ASSERT_TRUE(parseJson(json, doc, &error)) << error << "\n" << json;
    EXPECT_EQ(doc.find("model")->string, "bank");
    EXPECT_EQ(doc.find("stage")->string, "M2");
    EXPECT_EQ(doc.find("bank_file")->string, "floor.bank");
    EXPECT_EQ(doc.find("bank_sha256")->string, digest);
    EXPECT_EQ(doc.find("bank_json")->string, "match");
    EXPECT_EQ(doc.find("points")->number, static_cast<double>(out.gt.size()));
    EXPECT_DOUBLE_EQ(doc.find("miss_rate")->number, 0.0);
    EXPECT_GT(doc.find("fallback_vertex_rate")->number, 0.0);
    EXPECT_GT(doc.find("angle_gap_p90_deg")->number, doc.find("angle_gap_mean_deg")->number);
    EXPECT_EQ(json.find(tmp.path), std::string::npos);  // no directory in the result

    // A second identical frame doubles the counters; the alpha is unchanged.
    MapperFrame again;
    buildMapperFrame(frame, *model, &floor, 1, 0.0, again);
    EXPECT_EQ(again.alpha, out.alpha);
    EXPECT_EQ(bank_model->stats().queries(), 2 * static_cast<long long>(out.gt.size()));

    // The bank hash is part of the provenance.
    Provenance provenance;
    EXPECT_EQ(provenanceJson(provenance).find("semantic_bank"), std::string::npos);
    provenance.bank_file = path;
    provenance.bank_sha256 = digest;
    const std::string pj = provenanceJson(provenance);
    ASSERT_TRUE(parseJson(pj, doc, &error)) << error;
    ASSERT_NE(doc.find("semantic_bank"), nullptr);
    EXPECT_EQ(doc.find("semantic_bank")->find("sha256")->string, digest);
    EXPECT_EQ(doc.find("semantic_bank")->find("file")->string, "floor.bank");
}

TEST(HelixSimBank, MissIsVacuousAndCounted) {
    TempDir tmp;
    const Scene floor = makeFloor(3.0f);
    // Triangle (0, 2, 3) has no view at all; triangle (0, 1, 2) only at vertex 1.
    const std::vector<std::vector<TestView>> views = {
        {}, {makeView(Eigen::Vector3d(0, 0, -1), 1.2, 4, 30.0f)}, {}, {}};
    const std::string path = tmp.path + "/floor.bank";
    writeText(path, makeBankBytes(views));
    SemanticModelConfig config;
    config.model = "bank";
    config.bank_path = path;
    std::string error;
    std::unique_ptr<SemanticModel> model = makeSemanticModel(config, &error, &floor);
    ASSERT_NE(model, nullptr) << error;

    Bvh bvh;
    bvh.build(floor.vertices, floor.faces);
    CameraModel camera;
    camera.mount_pitch_deg = 90.0;
    const Renderer renderer(floor, bvh, camera);
    RenderedFrame frame;
    renderer.render(makeBodyPose(0.0, 0.0, 1.2, 0.0), noiseFree(), frame);

    MapperFrame out;
    buildMapperFrame(frame, *model, &floor, 0, 0.0, out);
    long long vacuous = 0;
    for (std::size_t i = 0; i < out.gt.size(); ++i) {
        const float* a = &out.alpha[i * 37];
        const bool all_ones = std::all_of(a, a + 37, [](float x) { return x == 1.0f; });
        const int32_t triangle = frame.triangle[out.pixel[i]];
        ASSERT_EQ(all_ones, triangle == 1) << out.pixel[i];
        vacuous += all_ones ? 1 : 0;
    }
    ASSERT_GT(vacuous, 1000);
    const BankModel* bank_model = dynamic_cast<const BankModel*>(model.get());
    ASSERT_NE(bank_model, nullptr);
    EXPECT_EQ(bank_model->stats().misses(), vacuous);
    EXPECT_NEAR(bank_model->stats().missRate(),
                static_cast<double>(vacuous) / static_cast<double>(out.gt.size()), 1e-12);
    EXPECT_EQ(bank_model->json_check, "absent");  // no <bank>.json next to the file
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
