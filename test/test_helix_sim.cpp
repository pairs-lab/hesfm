/**
 * @file test_helix_sim.cpp
 * @brief Unit tests of the HELIX teleport simulator: JSON reader, scene
 *        loader, BVH, camera model, renderer, depth noise, grid operations,
 *        path planner and the per-scan ground truth (prepare).
 * @author Anonymous Authors
 * @date 2026
 */

#include <gtest/gtest.h>

#include "helix_sim/bvh.h"
#include "helix_sim/camera.h"
#include "helix_sim/json_min.h"
#include "helix_sim/navgrid.h"
#include "helix_sim/prepare.h"
#include "helix_sim/scene.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <unistd.h>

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

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
