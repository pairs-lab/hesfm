/**
 * @file test_helix_bank2.cpp
 * @brief Unit tests of the multi-look evidence bank (bank format version 2)
 *        of the HELIX teleport simulator: the view distance, version
 *        detection, the reader on a bank written by the Python builder, the
 *        lookup in view space, the unchanged version-1 lookup and the look
 *        statistics of an episode.
 * @author Anonymous Authors
 * @date 2026
 */

#include <gtest/gtest.h>

#include "helix_sim/bank.h"
#include "helix_sim/bvh.h"
#include "helix_sim/camera.h"
#include "helix_sim/json_min.h"
#include "helix_sim/scene.h"
#include "helix_sim/semantic_model.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

using namespace helix_sim;

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDeg = kPi / 180.0;

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

/// Temporary directory removed at scope exit.
struct TempDir {
    std::string path;
    TempDir() {
        const char* base = std::getenv("TMPDIR");
        std::string pattern = std::string(base != nullptr ? base : "/tmp") + "/helix_bank2_XXXXXX";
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

/// One stored look of a test bank.
struct TestLook {
    Eigen::Vector3d dir = Eigen::Vector3d::UnitX();  ///< camera -> vertex
    double range = 1.0;                              ///< [m]
    std::array<uint8_t, 4> cls{{0, 1, 2, 3}};
    std::array<float, 4> alpha{{10.0f, 4.0f, 2.0f, 1.5f}};
    float resid = 33.0f;
    uint32_t frame = 0;                              ///< version 2 only
};

using Looks = std::vector<std::vector<TestLook>>;

/// A bank file in the layout of scripts/benchmark/helix_sim_bank.py: version
/// 1 without, version 2 with the frame array.
std::string makeBankBytes(const Looks& looks, uint32_t version, uint32_t slots,
                          uint32_t classes = 37, uint32_t top = 4,
                          const char* magic = "HXBK") {
    std::string s(magic, 4);
    put<uint32_t>(s, version);
    put<uint32_t>(s, static_cast<uint32_t>(looks.size()));
    put<uint32_t>(s, classes);
    put<uint32_t>(s, slots);
    put<uint32_t>(s, top);
    for (const auto& v : looks) {
        put<uint8_t>(s, static_cast<uint8_t>(v.size()));
    }
    for (const auto& v : looks) {
        for (uint32_t k = 0; k < slots; ++k) {
            for (int a = 0; a < 3; ++a) {
                const double value = k < v.size() ? v[k].dir.normalized()[a] * 127.0 : 0.0;
                put<int8_t>(s, static_cast<int8_t>(std::lround(value)));
            }
        }
    }
    for (const auto& v : looks) {
        for (uint32_t k = 0; k < slots; ++k) {
            put<uint16_t>(s, k < v.size() ? static_cast<uint16_t>(std::lround(v[k].range * 1000.0))
                                          : static_cast<uint16_t>(0));
        }
    }
    for (const auto& v : looks) {
        for (uint32_t k = 0; k < slots; ++k) {
            for (uint32_t t = 0; t < top; ++t) {
                put<uint8_t>(s, k < v.size() && t < 4 ? v[k].cls[t] : static_cast<uint8_t>(0));
            }
        }
    }
    for (const auto& v : looks) {
        for (uint32_t k = 0; k < slots; ++k) {
            for (uint32_t t = 0; t < top; ++t) {
                put<float>(s, k < v.size() && t < 4 ? v[k].alpha[t] : 0.0f);
            }
        }
    }
    for (const auto& v : looks) {
        for (uint32_t k = 0; k < slots; ++k) {
            put<float>(s, k < v.size() ? v[k].resid : 0.0f);
        }
    }
    if (version == kBankVersionMultiLook) {
        for (const auto& v : looks) {
            for (uint32_t k = 0; k < slots; ++k) {
                put<uint32_t>(s, k < v.size() ? v[k].frame : 0u);
            }
        }
    }
    return s;
}

TestLook makeLook(const Eigen::Vector3d& dir, double range, uint8_t top_class,
                  float top_alpha = 20.0f, uint32_t frame = 0) {
    TestLook v;
    v.dir = dir;
    v.range = range;
    v.cls = {{top_class, static_cast<uint8_t>((top_class + 1) % 37),
              static_cast<uint8_t>((top_class + 2) % 37),
              static_cast<uint8_t>((top_class + 3) % 37)}};
    v.alpha = {{top_alpha, 3.0f, 2.0f, 1.25f}};
    v.frame = frame;
    return v;
}

/// Unit vector in the horizontal plane at an azimuth [deg].
Eigen::Vector3d azimuth(double deg) {
    return Eigen::Vector3d(std::cos(deg * kDeg), std::sin(deg * kDeg), 0.0);
}

BankQuery makeQuery(const Eigen::Vector3d& dir, double range, int32_t vertex = 0) {
    BankQuery q;
    q.vertices = {{vertex, vertex, vertex}};
    q.weights = {{1.0f, 0.0f, 0.0f}};
    q.view_dir = dir.normalized().cast<float>();
    q.range = static_cast<float>(range);
    return q;
}

int argMax(const std::vector<float>& alpha) {
    return static_cast<int>(std::max_element(alpha.begin(), alpha.end()) - alpha.begin());
}

/// Load `bytes` as a bank; fails the test on an error.
void loadBank(const std::string& bytes, EvidenceBank& bank) {
    TempDir tmp;
    ASSERT_FALSE(tmp.path.empty());
    writeText(tmp.path + "/a.bank", bytes);
    std::string error;
    ASSERT_TRUE(bank.load(tmp.path + "/a.bank", 0, &error)) << error;
}

/// The error a damaged bank is refused with ("" if it loads).
std::string loadError(const std::string& bytes, std::size_t expected_vertices = 0) {
    TempDir tmp;
    writeText(tmp.path + "/a.bank", bytes);
    EvidenceBank bank;
    std::string error;
    return bank.load(tmp.path + "/a.bank", expected_vertices, &error) ? std::string() : error;
}

/// The slot rule of a version-1 bank exactly as round 1 shipped it: the
/// largest dot product, within kBankDotTie the smaller range gap, then the
/// lower slot. Returns the slot and its dot product and range gap.
int roundOneSlot(const EvidenceBank& bank, int32_t vertex, const Eigen::Vector3d& view,
                 double range, double& best_dot, double& best_gap) {
    int best = -1;
    best_dot = 0.0;
    best_gap = 0.0;
    for (int slot = 0; slot < bank.count(vertex); ++slot) {
        const double dot = bank.direction(vertex, slot).dot(view);
        const double gap = std::fabs(bank.rangeMetres(vertex, slot) - range);
        const bool better = best < 0 || dot > best_dot + kBankDotTie ||
                            (dot >= best_dot - kBankDotTie && gap < best_gap);
        if (better) {
            best = slot;
            best_dot = dot;
            best_gap = gap;
        }
    }
    return best;
}

/// The slot rule of a version-2 bank, restated: the smallest view distance,
/// the lower slot on a tie.
int nearestInViewSpace(const EvidenceBank& bank, int32_t vertex, const Eigen::Vector3d& view,
                       double range, double& best_dist) {
    int best = -1;
    best_dist = 0.0;
    for (int slot = 0; slot < bank.count(vertex); ++slot) {
        const double dist = bankViewDistance(bank.direction(vertex, slot),
                                             bank.rangeMetres(vertex, slot), view, range);
        if (best < 0 || dist < best_dist) {
            best = slot;
            best_dist = dist;
        }
    }
    return best;
}

/// Random looks for `vertices` vertices, 0..slots looks each.
Looks randomLooks(std::mt19937& rng, int vertices, int slots) {
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    std::uniform_real_distribution<double> range(0.4, 6.0);
    std::uniform_int_distribution<int> count(0, slots);
    std::uniform_int_distribution<int> cls(0, 36);
    Looks looks(static_cast<std::size_t>(vertices));
    for (auto& v : looks) {
        const int n = count(rng);
        for (int i = 0; i < n; ++i) {
            Eigen::Vector3d d(unit(rng), unit(rng), unit(rng));
            if (d.norm() < 0.1) {
                d = Eigen::Vector3d::UnitZ();
            }
            v.push_back(makeLook(d, range(rng), static_cast<uint8_t>(cls(rng)), 20.0f,
                                 static_cast<uint32_t>(i)));
        }
    }
    return looks;
}

/// Floor quad of half size `h` at z = 0.
Scene makeFloor(float h) {
    Scene scene;
    scene.name = "floor";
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

// -----------------------------------------------------------------------------
// The bank that the Python writer wrote
// -----------------------------------------------------------------------------

// The bytes of the synthetic version-2 bank of
// scripts/benchmark/tests/test_helix_sim_bank.py (_fixture_arrays), written
// by helix_sim_bank.write_bank and printed with
//   python scripts/benchmark/tests/test_helix_sim_bank.py --print-fixture
// That Python test compares the writer's output with these lines on every
// run (test_cpp_fixture_matches_the_python_writer).
// BEGIN PYTHON FIXTURE
const char* const kPythonFixtureHex =
    "4858424b02000000030000002500000010000000040000001005009ca3d8c1d81fe60d9d0b42e430ae2b55e3a9b118f0"
    "d64d37fbb9b520eefc452343a158c1c6c408ebf94f102ecd356314a7c0ddccf524f12aa2165fe93bcb30000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "00000000000000000000000000000000000000000000000000000090011902a2022b03b4033d04c6044f05d8056106ea"
    "067307fc0785080e099709780501068a0613079c07000000000000000000000000000000000000000000000000000000"
    "00000000000000000000000000000000000000000000000000000000070e15030a1118060d141b0910171e0c131a210f"
    "161d2412192002151c2305181f01081b22040b1e00070e21030a1124060d1402091017050c131a080f161d050c131a08"
    "0f161d0b1219200e151c2311181f01000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000a441000092410000804100005c410000a84100"
    "00964100008441000064410000ac4100009a410000884100006c410000b04100009e4100008c41000074410000b44100"
    "00a2410000904100007c410000b8410000a64100009441000082410000bc410000aa4100009841000086410000c04100"
    "00ae4100009c4100008a410000c4410000b2410000a04100008e410000c8410000b6410000a441000092410000cc4100"
    "00ba410000a841000096410000d0410000be410000ac4100009a410000d4410000c2410000b04100009e410000d84100"
    "00c6410000b4410000a2410000dc410000ca410000b8410000a6410000e0410000ce410000bc410000aa410000ac4100"
    "009a410000884100006c410000b04100009e4100008c41000074410000b4410000a2410000904100007c410000b84100"
    "00a64100009441000082410000bc410000aa410000984100008641000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000004420080044200000542008005420000064200"
    "80064200000742008007420000084200800842000009420080094200000a4200800a4200000b4200800b420000084200"
    "800842000009420080094200000a42000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000030000001400000025000000360000004700000058"
    "000000690000007a0000008b0000009c000000ad000000be000000cf000000e0000000f1000000020100007311010084"
    "11010095110100a6110100b7110100000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000";
// END PYTHON FIXTURE

std::string fromHex(const std::string& hex) {
    const auto nibble = [](char c) {
        return c >= '0' && c <= '9' ? c - '0' : c - 'a' + 10;
    };
    std::string bytes;
    bytes.reserve(hex.size() / 2);
    for (std::size_t i = 0; i + 1 < hex.size(); i += 2) {
        bytes.push_back(static_cast<char>(nibble(hex[i]) * 16 + nibble(hex[i + 1])));
    }
    return bytes;
}

constexpr int kFixtureVertices = 3;
constexpr int kFixtureCount[kFixtureVertices] = {16, 5, 0};

/// Look j of vertex i of the Python fixture: the formulas of _fixture_arrays.
struct FixtureLook {
    std::array<int, 3> dir;
    int range_mm;
    std::array<int, 4> cls;
    std::array<float, 4> alpha;
    float resid;
    long long frame;
};

FixtureLook fixtureLook(int i, int j) {
    FixtureLook look;
    look.dir = {{(37 * j + 11 * i) % 201 - 100, (53 * j + 29 * i + 7) % 201 - 100,
                 (71 * j + 5 * i + 60) % 201 - 100}};
    look.range_mm = 400 + 137 * j + 1000 * i;
    look.resid = 33.0f + 0.125f * static_cast<float>(j) + static_cast<float>(i);
    look.frame = 70000LL * i + 17 * j + 3;
    for (int c = 0; c < 4; ++c) {
        look.cls[static_cast<std::size_t>(c)] = (5 * i + 3 * j + 7 * c) % 37;
        look.alpha[static_cast<std::size_t>(c)] =
            20.5f - 2.25f * static_cast<float>(c) + 0.5f * static_cast<float>(j) +
            static_cast<float>(i);
    }
    return look;
}

}  // namespace

// =============================================================================
// View distance
// =============================================================================

TEST(HelixBank2View, DistanceKnownValues) {
    const Eigen::Vector3d x = Eigen::Vector3d::UnitX();
    const Eigen::Vector3d y = Eigen::Vector3d::UnitY();
    EXPECT_DOUBLE_EQ(bankViewDistance(x, 2.0, x, 2.0), 0.0);
    EXPECT_NEAR(bankViewDistance(x, 1.0, y, 1.0), 90.0, 1e-12);
    EXPECT_NEAR(bankViewDistance(x, 1.0, -x, 1.0), 180.0, 1e-12);
    // One octave of range counts like 45 degrees, in either order.
    EXPECT_NEAR(bankViewDistance(x, 1.0, x, 2.0), 45.0, 1e-12);
    EXPECT_NEAR(bankViewDistance(x, 2.0, x, 1.0), 45.0, 1e-12);
    EXPECT_NEAR(bankViewDistance(x, 0.5, x, 2.0), 90.0, 1e-12);
    // Both terms add up: 60 degrees and half the range.
    EXPECT_NEAR(bankViewDistance(azimuth(0.0), 3.0, azimuth(60.0), 1.5), 105.0, 1e-9);
    EXPECT_NEAR(bankViewDistance(azimuth(30.0), 2.0, azimuth(0.0), 1.0), 75.0, 1e-9);
    // A range below 1 mm counts as 1 mm; a bad range does not give NaN.
    EXPECT_DOUBLE_EQ(bankViewDistance(x, 0.0, x, 1e-3), 0.0);
    EXPECT_NEAR(bankViewDistance(x, 1e-9, x, 1.024), 450.0, 1e-9);
    EXPECT_NEAR(bankViewDistance(x, -5.0, x, 0.002), 45.0, 1e-9);
    EXPECT_FALSE(std::isnan(bankViewDistance(x, std::nan(""), y, 1.0)));
    // Dot products a rounding step outside [-1, 1] are clamped.
    EXPECT_DOUBLE_EQ(bankViewDistance(1.0000001 * x, 1.0, x, 1.0), 0.0);
    EXPECT_DOUBLE_EQ(kBankViewRangeWeightDeg, 45.0);
}

// =============================================================================
// File format: sizes, version detection, validation
// =============================================================================

TEST(HelixBank2Format, FileSizeOfBothVersions) {
    EXPECT_EQ(bankFileSize(4), 24u + 233u * 4u);                      // version 1 default
    EXPECT_EQ(bankFileSize(4, 8, 4, kBankVersion), 24u + 233u * 4u);
    EXPECT_EQ(bankFileSize(4, 16, 4, kBankVersionMultiLook), 24u + 529u * 4u);
    EXPECT_EQ(bankFileSize(4, 8, 4, kBankVersionMultiLook), 24u + 265u * 4u);
    EXPECT_EQ(bankFileSize(78769, 16, 4, kBankVersionMultiLook), 41668825u);  // scene0316_00
    const Looks looks = {{makeLook(azimuth(0.0), 1.0, 5)}, {}, {}, {}};
    EXPECT_EQ(makeBankBytes(looks, 1, 8).size(), bankFileSize(4));
    EXPECT_EQ(makeBankBytes(looks, 2, 16).size(), bankFileSize(4, 16, 4, 2));
    EXPECT_EQ(kBankLooks, 16u);
}

TEST(HelixBank2Format, VersionIsDetectedFromTheHeader) {
    const Looks looks = {
        {makeLook(azimuth(0.0), 1.0, 5, 20.0f, 7), makeLook(azimuth(90.0), 0.5, 6, 20.0f, 123456)},
        {},
        {makeLook(azimuth(180.0), 2.0, 7, 20.0f, 9)}};

    EvidenceBank one;
    loadBank(makeBankBytes(looks, 1, 8), one);
    EXPECT_EQ(one.version(), 1);
    EXPECT_EQ(one.numSlots(), 8);
    EXPECT_EQ(one.numVertices(), 3u);
    EXPECT_EQ(one.numVerticesWithView(), 2u);
    EXPECT_EQ(one.numLooks(), 3u);
    EXPECT_EQ(one.frameIndex(0, 0), -1);  // version 1 stores no frame

    EvidenceBank two;
    loadBank(makeBankBytes(looks, 2, 16), two);
    EXPECT_EQ(two.version(), 2);
    EXPECT_EQ(two.numSlots(), 16);
    EXPECT_EQ(two.numTop(), 4);
    EXPECT_EQ(two.numClasses(), 37);
    EXPECT_EQ(two.numVerticesWithView(), 2u);
    EXPECT_EQ(two.numLooks(), 3u);
    EXPECT_EQ(two.count(0), 2);
    EXPECT_EQ(two.count(1), 0);
    EXPECT_EQ(two.count(2), 1);
    EXPECT_EQ(two.frameIndex(0, 0), 7);
    EXPECT_EQ(two.frameIndex(0, 1), 123456);  // more than 16 bits
    EXPECT_EQ(two.frameIndex(2, 0), 9);
    // The nearest-range look of a vertex; -1 without a look.
    EXPECT_EQ(two.nearestSlot(0), 1);
    EXPECT_EQ(two.nearestSlot(1), -1);
    EXPECT_EQ(two.nearestSlot(2), 0);
    EXPECT_EQ(one.nearestSlot(0), 1);

    // Both versions hold the same looks.
    for (int slot = 0; slot < 2; ++slot) {
        EXPECT_EQ(one.direction(0, slot), two.direction(0, slot));
        EXPECT_DOUBLE_EQ(one.rangeMetres(0, slot), two.rangeMetres(0, slot));
        EXPECT_DOUBLE_EQ(one.strength(0, slot), two.strength(0, slot));
    }
    // A version-2 bank may have any K in 1..64.
    for (const uint32_t k : {1u, 2u, 4u, 64u}) {
        EvidenceBank bank;
        loadBank(makeBankBytes({{makeLook(azimuth(0.0), 1.0, 5)}}, 2, k), bank);
        EXPECT_EQ(bank.numSlots(), static_cast<int>(k));
        EXPECT_EQ(bank.fileBytes(), bankFileSize(1, k, 4, 2));
    }
    EXPECT_NE(one.sha256(), two.sha256());
}

TEST(HelixBank2Format, DamagedFilesAreRefused) {
    const Looks looks = {{makeLook(azimuth(0.0), 1.0, 5)}, {}, {}, {}};
    const std::string v2 = makeBankBytes(looks, 2, 16);
    EXPECT_EQ(loadError(v2, 4), "");
    EXPECT_NE(loadError(makeBankBytes(looks, 3, 16)).find("version 3"), std::string::npos);
    EXPECT_NE(loadError(makeBankBytes(looks, 0, 8)).find("version 0"), std::string::npos);
    EXPECT_NE(loadError(makeBankBytes(looks, 2, 16, 37, 4, "HXBX")).find("magic"),
              std::string::npos);
    EXPECT_NE(loadError(v2, 5).find("the mesh has 5"), std::string::npos);
    EXPECT_NE(loadError(makeBankBytes(looks, 2, 16, 36)).find("C = 36"), std::string::npos);
    EXPECT_NE(loadError(makeBankBytes(looks, 2, 16, 37, 2)).find("T = 2"), std::string::npos);
    EXPECT_NE(loadError(makeBankBytes(looks, 2, 65)).find("K = 65"), std::string::npos);
    EXPECT_NE(loadError(makeBankBytes({{}, {}, {}, {}}, 2, 0)).find("K = 0"),
              std::string::npos);
    EXPECT_NE(loadError(v2.substr(0, v2.size() - 1)).find("file size"), std::string::npos);
    EXPECT_NE(loadError(v2 + "x").find("file size"), std::string::npos);
    EXPECT_NE(loadError(v2.substr(0, 10)).find("header"), std::string::npos);
    // A version-1 payload under a version-2 header (and the reverse) has the
    // wrong size; a version-1 bank must still have K = 8.
    std::string wrong = makeBankBytes(looks, 1, 8);
    wrong[4] = 2;
    EXPECT_NE(loadError(wrong).find("version 2"), std::string::npos);
    wrong = v2;
    wrong[4] = 1;
    EXPECT_NE(loadError(wrong).find("K = 16"), std::string::npos);
    EXPECT_NE(loadError(makeBankBytes(looks, 1, 16)).find("K = 16"), std::string::npos);
    {
        std::string bad = v2;
        bad[24] = 17;  // count[0] > K
        EXPECT_NE(loadError(bad).find("more than K"), std::string::npos);
        bad = v2;
        bad[24 + 4 + 4 * 16 * 3 + 4 * 16 * 2] = 37;  // cls of vertex 0, slot 0
        EXPECT_NE(loadError(bad).find("class id"), std::string::npos);
    }
}

TEST(HelixBank2Format, ReadsTheBankWrittenByThePythonWriter) {
    const std::string bytes = fromHex(kPythonFixtureHex);
    ASSERT_EQ(bytes.size(), bankFileSize(kFixtureVertices, 16, 4, kBankVersionMultiLook));
    EvidenceBank bank;
    loadBank(bytes, bank);
    EXPECT_EQ(bank.version(), 2);
    EXPECT_EQ(bank.numVertices(), 3u);
    EXPECT_EQ(bank.numClasses(), 37);
    EXPECT_EQ(bank.numSlots(), 16);
    EXPECT_EQ(bank.numTop(), 4);
    EXPECT_EQ(bank.numVerticesWithView(), 2u);
    EXPECT_EQ(bank.numLooks(), 21u);
    EXPECT_EQ(bank.sha256(),
              sha256Hex(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size()));

    std::vector<float> alpha(37);
    for (int i = 0; i < kFixtureVertices; ++i) {
        ASSERT_EQ(bank.count(i), kFixtureCount[i]) << i;
        EXPECT_EQ(bank.nearestSlot(i), kFixtureCount[i] > 0 ? 0 : -1);  // ranges ascend
        for (int j = 0; j < kFixtureCount[i]; ++j) {
            const FixtureLook want = fixtureLook(i, j);
            const Eigen::Vector3d dir(want.dir[0], want.dir[1], want.dir[2]);
            EXPECT_LT((bank.direction(i, j) - dir.normalized()).norm(), 1e-15) << i << " " << j;
            EXPECT_DOUBLE_EQ(bank.rangeMetres(i, j), 0.001 * want.range_mm);
            EXPECT_EQ(bank.frameIndex(i, j), want.frame);
            double strength = want.resid;
            for (int c = 0; c < 4; ++c) {
                strength += want.alpha[static_cast<std::size_t>(c)];
            }
            EXPECT_DOUBLE_EQ(bank.strength(i, j), strength);
            // alpha over the 37 classes: the four stored values, and the
            // residual shared by the 33 others.
            bank.reconstruct(i, j, alpha.data());
            std::vector<float> expected(37, want.resid / 33.0f);
            for (int c = 0; c < 4; ++c) {
                expected[static_cast<std::size_t>(want.cls[static_cast<std::size_t>(c)])] =
                    want.alpha[static_cast<std::size_t>(c)];
            }
            for (int c = 0; c < 37; ++c) {
                EXPECT_FLOAT_EQ(alpha[static_cast<std::size_t>(c)],
                                expected[static_cast<std::size_t>(c)])
                    << i << " " << j << " " << c;
            }
        }
    }
    // A look that the lookup returns is the stored one, value for value.
    const FixtureLook want = fixtureLook(1, 3);
    const Eigen::Vector3d dir = Eigen::Vector3d(want.dir[0], want.dir[1], want.dir[2]);
    const BankSample s = bank.lookup(makeQuery(dir, 0.001 * want.range_mm, 1), alpha.data());
    EXPECT_TRUE(s.found);
    EXPECT_EQ(s.slot, 3);
    EXPECT_NEAR(s.view_dist, 0.0, 1e-3);
    EXPECT_EQ(argMax(alpha), want.cls[0]);
    EXPECT_FLOAT_EQ(alpha[static_cast<std::size_t>(want.cls[0])], want.alpha[0]);
    // Vertex 2 has no look: a miss.
    EXPECT_FALSE(bank.lookup(makeQuery(dir, 1.0, 2), alpha.data()).found);
}

// =============================================================================
// Lookup
// =============================================================================

TEST(HelixBank2Lookup, PicksTheNearestLookInViewSpace) {
    // Three looks at one vertex: A straight on at 1 m, B straight on at 4 m,
    // C from 40 degrees to the side at 1 m.
    const Looks looks = {{makeLook(azimuth(0.0), 1.0, 5), makeLook(azimuth(0.0), 4.0, 6),
                          makeLook(azimuth(40.0), 1.0, 7)}};
    EvidenceBank bank;
    loadBank(makeBankBytes(looks, 2, 16), bank);
    std::vector<float> alpha(37);

    // Straight on at 1 m: A, at distance 0.
    BankSample s = bank.lookup(makeQuery(azimuth(0.0), 1.0), alpha.data());
    EXPECT_TRUE(s.found);
    EXPECT_EQ(s.slot, 0);
    EXPECT_EQ(argMax(alpha), 5);
    EXPECT_NEAR(s.view_dist, 0.0, 1e-3);
    EXPECT_TRUE(s.nearest_look);
    // Straight on at 3 m: B (45 * log2(4 / 3) = 18.7) beats A (71.3) and C.
    s = bank.lookup(makeQuery(azimuth(0.0), 3.0), alpha.data());
    EXPECT_EQ(s.slot, 1);
    EXPECT_EQ(argMax(alpha), 6);
    EXPECT_NEAR(s.view_dist, 45.0 * std::log2(4.0 / 3.0), 1e-3);
    EXPECT_NEAR(s.range_gap_m, 1.0, 1e-6);
    EXPECT_NEAR(s.angle_deg, 0.0, 1e-3);
    EXPECT_FALSE(s.nearest_look);
    // 25 degrees to the side at 1 m: C (15) beats A (25).
    s = bank.lookup(makeQuery(azimuth(25.0), 1.0), alpha.data());
    EXPECT_EQ(s.slot, 2);
    EXPECT_EQ(argMax(alpha), 7);
    EXPECT_NEAR(s.view_dist, 15.0, 0.5);  // the stored direction is an int8 vector
    EXPECT_NEAR(s.angle_deg, 15.0, 0.5);
    // 30 degrees to the side at 2 m: A is 30 + 45 = 75, B is 30 + 45 = 75
    // and C is 10 + 45 = 55.
    s = bank.lookup(makeQuery(azimuth(30.0), 2.0), alpha.data());
    EXPECT_EQ(s.slot, 2);
    // The range decides between two looks of one direction: 1.9 m is nearer
    // to 1 m (41.7) than to 4 m (48.3) on the log scale, 2.1 m is not.
    EXPECT_EQ(bank.lookup(makeQuery(azimuth(0.0), 1.9), alpha.data()).slot, 0);
    EXPECT_EQ(bank.lookup(makeQuery(azimuth(0.0), 2.1), alpha.data()).slot, 1);

    // The same looks in a version-1 bank follow the round-1 rule instead.
    // 22 degrees to the side at 4 m: version 1 takes the nearest direction
    // (C, 18 degrees off, although its range is 3 m off); version 2 takes B
    // (22 degrees off at the right range) over C (18 + 90).
    EvidenceBank one;
    loadBank(makeBankBytes(looks, 1, 8), one);
    EXPECT_EQ(one.lookup(makeQuery(azimuth(22.0), 4.0), alpha.data()).slot, 2);
    EXPECT_EQ(bank.lookup(makeQuery(azimuth(22.0), 4.0), alpha.data()).slot, 1);
}

TEST(HelixBank2Lookup, TiesGoToTheLowerSlot) {
    // Two identical stored looks, and two mirror images of the query.
    const Looks looks = {
        {makeLook(azimuth(10.0), 2.0, 5), makeLook(azimuth(10.0), 2.0, 6)},
        {makeLook(Eigen::Vector3d(100, 50, 0), 1.0, 7), makeLook(Eigen::Vector3d(100, -50, 0), 1.0, 8)},
        {makeLook(azimuth(0.0), 1.0, 9), makeLook(azimuth(0.0), 4.0, 10)}};
    EvidenceBank bank;
    loadBank(makeBankBytes(looks, 2, 16), bank);
    std::vector<float> alpha(37);
    EXPECT_EQ(bank.lookup(makeQuery(azimuth(10.0), 2.0, 0), alpha.data()).slot, 0);
    EXPECT_EQ(bank.lookup(makeQuery(azimuth(70.0), 0.5, 0), alpha.data()).slot, 0);
    EXPECT_EQ(argMax(alpha), 5);
    // The query lies in the mirror plane of the two looks of vertex 1.
    const BankSample s = bank.lookup(makeQuery(Eigen::Vector3d::UnitX(), 1.0, 1), alpha.data());
    EXPECT_EQ(s.slot, 0);
    EXPECT_EQ(bankViewDistance(bank.direction(1, 0), 1.0, Eigen::Vector3d::UnitX(), 1.0),
              bankViewDistance(bank.direction(1, 1), 1.0, Eigen::Vector3d::UnitX(), 1.0));
    // 2 m is the geometric middle of 1 m and 4 m: both are one octave away.
    EXPECT_EQ(bank.lookup(makeQuery(azimuth(0.0), 2.0, 2), alpha.data()).slot, 0);
    // A range that is not a number or not positive still returns a look.
    BankQuery q = makeQuery(azimuth(0.0), 2.0, 2);
    q.range = std::nanf("");
    EXPECT_TRUE(bank.lookup(q, alpha.data()).found);
    q.range = 0.0f;
    EXPECT_EQ(bank.lookup(q, alpha.data()).slot, 0);
}

TEST(HelixBank2Lookup, MatchesTheRestatedRuleOnRandomBanks) {
    std::mt19937 rng(20261117);
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    std::uniform_real_distribution<double> range(0.3, 7.0);
    const int vertices = 40;
    const Looks looks = randomLooks(rng, vertices, 16);
    EvidenceBank bank;
    loadBank(makeBankBytes(looks, 2, 16), bank);
    std::vector<float> alpha(37);
    std::vector<float> expected(37);
    int checked = 0;
    for (int trial = 0; trial < 4000; ++trial) {
        const int vertex = trial % vertices;
        Eigen::Vector3d dir(unit(rng), unit(rng), unit(rng));
        if (dir.norm() < 0.1) {
            dir = Eigen::Vector3d::UnitY();
        }
        const BankQuery q = makeQuery(dir, range(rng), vertex);
        const BankSample s = bank.lookup(q, alpha.data());
        if (bank.count(vertex) == 0) {
            EXPECT_FALSE(s.found);
            continue;
        }
        const Eigen::Vector3d view = q.view_dir.cast<double>().normalized();
        double dist = 0.0;
        const int want = nearestInViewSpace(bank, vertex, view, q.range, dist);
        ASSERT_EQ(s.slot, want) << trial;
        EXPECT_DOUBLE_EQ(s.view_dist, dist);
        // 1e-12: the library may fuse the multiply of rangeMetres() into the
        // subtraction (-march=native), the test calls it out of line.
        EXPECT_NEAR(s.range_gap_m, std::fabs(bank.rangeMetres(vertex, want) - q.range), 1e-12);
        EXPECT_NEAR(s.angle_deg, std::acos(std::min(1.0, bank.direction(vertex, want).dot(view))) / kDeg,
                    1e-9);
        EXPECT_EQ(s.nearest_look, want == bank.nearestSlot(vertex));
        // No stored look is nearer than the one returned.
        for (int slot = 0; slot < bank.count(vertex); ++slot) {
            EXPECT_GE(bankViewDistance(bank.direction(vertex, slot), bank.rangeMetres(vertex, slot),
                                       view, q.range),
                      s.view_dist);
        }
        bank.reconstruct(vertex, want, expected.data());
        EXPECT_EQ(alpha, expected);
        ++checked;
    }
    EXPECT_GT(checked, 3000);
}

TEST(HelixBank2Lookup, VersionOneKeepsItsRule) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    std::uniform_real_distribution<double> range(0.3, 7.0);
    const int vertices = 40;
    Looks looks = randomLooks(rng, vertices, 8);
    // Exact direction ties as well: the range gap, then the lower slot.
    looks[0] = {makeLook(azimuth(20.0), 1.0, 5), makeLook(azimuth(20.0), 3.0, 6),
                makeLook(azimuth(20.0), 2.2, 7)};
    looks[1] = {makeLook(azimuth(20.0), 1.0, 5), makeLook(azimuth(20.0), 3.0, 6)};
    EvidenceBank one;
    loadBank(makeBankBytes(looks, 1, 8), one);
    EvidenceBank two;
    loadBank(makeBankBytes(looks, 2, 8), two);
    std::vector<float> alpha(37);
    std::vector<float> expected(37);
    int differ = 0;
    int checked = 0;
    for (int trial = 0; trial < 4000; ++trial) {
        const int vertex = trial % vertices;
        Eigen::Vector3d dir(unit(rng), unit(rng), unit(rng));
        if (dir.norm() < 0.1 || vertex < 2) {
            dir = azimuth(20.0 + 3.0 * (trial % 5));
        }
        const BankQuery q = makeQuery(dir, vertex == 1 ? 2.0 : range(rng), vertex);
        const BankSample s = one.lookup(q, alpha.data());
        if (one.count(vertex) == 0) {
            EXPECT_FALSE(s.found);
            continue;
        }
        const Eigen::Vector3d view = q.view_dir.cast<double>().normalized();
        double dot = 0.0;
        double gap = 0.0;
        const int want = roundOneSlot(one, vertex, view, q.range, dot, gap);
        ASSERT_EQ(s.slot, want) << trial;
        // The reported gaps are the round-1 expressions.
        EXPECT_DOUBLE_EQ(s.angle_deg, std::acos(std::min(1.0, std::max(-1.0, dot))) * 180.0 /
                                          3.14159265358979323846);
        EXPECT_NEAR(s.range_gap_m, gap, 1e-12);  // see the fused multiply above
        EXPECT_EQ(s.vertex, vertex);
        EXPECT_EQ(s.vertex_rank, 0);
        one.reconstruct(vertex, want, expected.data());
        EXPECT_EQ(alpha, expected);
        // The new statistics describe the look that the old rule chose.
        EXPECT_DOUBLE_EQ(s.view_dist, bankViewDistance(one.direction(vertex, want),
                                                       one.rangeMetres(vertex, want), view,
                                                       q.range));
        differ += two.lookup(q, alpha.data()).slot != want ? 1 : 0;
        ++checked;
    }
    EXPECT_GT(checked, 3000);
    // The same looks under a version-2 header are looked up differently often
    // enough: the two rules are not the same rule.
    EXPECT_GT(differ, 200);
    // Equal direction and equal range gap (1 m and 3 m around 2 m): slot 0.
    EXPECT_EQ(one.lookup(makeQuery(azimuth(23.0), 2.0, 1), alpha.data()).slot, 0);
}

// =============================================================================
// Statistics
// =============================================================================

TEST(HelixBank2Stats, CountsDistinctLooksNearestShareAndViewDistance) {
    BankStats stats;
    EXPECT_EQ(stats.observedVertices(), 0);
    EXPECT_DOUBLE_EQ(stats.meanDistinctLooks(), 0.0);
    EXPECT_DOUBLE_EQ(stats.meanViewDistance(), 0.0);
    EXPECT_DOUBLE_EQ(stats.viewDistanceQuantile(0.9), 0.0);
    EXPECT_DOUBLE_EQ(stats.nearestLookShare(), 0.0);

    const auto hit = [](int32_t vertex, int slot, double dist, bool nearest) {
        BankSample s;
        s.found = true;
        s.vertex = vertex;
        s.vertex_rank = 0;
        s.slot = slot;
        s.view_dist = dist;
        s.nearest_look = nearest;
        return s;
    };
    // Vertex 5: slots 0, 0, 3 -> 2 distinct looks. Vertex 9: slot 15 twice ->
    // 1. Vertex 2: slots 0, 1, 2, 63 -> 4. A miss counts for nothing.
    stats.add(hit(5, 0, 10.0, true));
    stats.add(hit(5, 0, 20.0, true));
    stats.add(hit(5, 3, 30.0, false));
    stats.add(hit(9, 15, 40.0, false));
    stats.add(hit(9, 15, 50.0, false));
    stats.add(hit(2, 0, 60.0, true));
    stats.add(hit(2, 1, 70.0, false));
    stats.add(hit(2, 2, 80.0, false));
    stats.add(hit(2, 63, 90.0, false));
    stats.add(BankSample());
    EXPECT_EQ(stats.queries(), 10);
    EXPECT_EQ(stats.misses(), 1);
    EXPECT_EQ(stats.observedVertices(), 3);
    EXPECT_DOUBLE_EQ(stats.meanDistinctLooks(), 7.0 / 3.0);
    EXPECT_DOUBLE_EQ(stats.meanViewDistance(), 50.0);
    EXPECT_DOUBLE_EQ(stats.nearestLookShare(), 3.0 / 9.0);
    EXPECT_NEAR(stats.viewDistanceQuantile(0.5), 50.0, 0.1);
    EXPECT_NEAR(stats.viewDistanceQuantile(0.9), 90.0, 0.1);

    // A uniform spread of distances, and one beyond the histogram.
    BankStats uniform;
    for (int i = 0; i < 1000; ++i) {
        uniform.add(hit(0, 0, 0.05 + 0.3 * i, false));  // 0.05 .. 299.75
    }
    EXPECT_NEAR(uniform.viewDistanceQuantile(0.9), 270.0, 0.4);
    EXPECT_NEAR(uniform.viewDistanceQuantile(0.5), 150.0, 0.4);
    BankStats far;
    far.add(hit(0, 0, 5000.0, false));
    far.add(hit(0, 0, std::numeric_limits<double>::infinity(), false));
    EXPECT_NEAR(far.viewDistanceQuantile(0.9), 900.0, 0.2);  // the last bin
    // A sample without a vertex (as the round-1 tests build it) is counted
    // but not tracked.
    BankSample bare;
    bare.found = true;
    bare.angle_deg = 10.0;
    BankStats legacy;
    legacy.add(bare);
    EXPECT_EQ(legacy.observedVertices(), 0);
    EXPECT_DOUBLE_EQ(legacy.meanAngleDeg(), 10.0);
}

// =============================================================================
// Model: the statistics of an episode
// =============================================================================

namespace {

/// Looks of the floor vertices: straight down from 1.2 m, straight down from
/// 3.2 m, and from 50 degrees off the vertical at 1.2 m.
Looks floorLooks() {
    const Eigen::Vector3d down(0.0, 0.0, -1.0);
    const Eigen::Vector3d slant(std::sin(50.0 * kDeg), 0.0, -std::cos(50.0 * kDeg));
    Looks looks(4);
    for (int v = 0; v < 4; ++v) {
        looks[static_cast<std::size_t>(v)] = {
            makeLook(down, 1.2, static_cast<uint8_t>(1 + v), 30.0f, 10),
            makeLook(down, 3.2, static_cast<uint8_t>(11 + v), 30.0f, 20),
            makeLook(slant, 1.2, static_cast<uint8_t>(21 + v), 30.0f, 30)};
    }
    return looks;
}

/// What the model must report after the frames in `frames`, from the
/// rendered pixels and the public lookup rule alone.
struct ExpectedStats {
    long long points = 0;
    double view_dist_sum = 0.0;
    long long nearest = 0;
    std::set<std::pair<int32_t, int>> used;  ///< (vertex, slot)
    std::set<int32_t> vertices;
};

void addExpected(const EvidenceBank& bank, const Scene& scene, const RenderedFrame& frame,
                 ExpectedStats& expected) {
    for (const int32_t pixel : frame.returns) {
        const std::size_t i = static_cast<std::size_t>(pixel);
        const auto& face = scene.faces[static_cast<std::size_t>(frame.triangle[i])];
        const float u = frame.bary_u[i];
        const float v = frame.bary_v[i];
        const std::array<float, 3> w{{1.0f - u - v, u, v}};
        const int corner = static_cast<int>(std::max_element(w.begin(), w.end()) - w.begin());
        const int32_t vertex = face[static_cast<std::size_t>(corner)];
        const Eigen::Vector3d view = frame.direction[i].cast<double>().normalized();
        const double range = frame.range_noisy[i];
        double dist = 0.0;
        const int slot = bank.version() == 2
                             ? nearestInViewSpace(bank, vertex, view, range, dist)
                             : -1;
        double dot = 0.0;
        double gap = 0.0;
        const int used = slot >= 0 ? slot : roundOneSlot(bank, vertex, view, range, dot, gap);
        if (slot < 0) {
            dist = bankViewDistance(bank.direction(vertex, used), bank.rangeMetres(vertex, used),
                                    view, range);
        }
        ++expected.points;
        expected.view_dist_sum += dist;
        expected.nearest += used == bank.nearestSlot(vertex) ? 1 : 0;
        expected.used.insert({vertex, used});
        expected.vertices.insert(vertex);
    }
}

}  // namespace

TEST(HelixBank2Model, ReportsTheLookStatisticsOfBothVersions) {
    const Scene floor = makeFloor(3.0f);
    Bvh bvh;
    bvh.build(floor.vertices, floor.faces);
    CameraModel camera;
    camera.mount_pitch_deg = 90.0;  // straight down
    const Renderer renderer(floor, bvh, camera);
    // A low frame, then a high one: the high frame is nearer to the 3.2 m look.
    RenderedFrame low;
    RenderedFrame high;
    renderer.render(makeBodyPose(0.4, -0.3, 1.2, 0.0), noiseFree(), low);
    renderer.render(makeBodyPose(-0.2, 0.5, 3.0, 0.0), noiseFree(), high);
    ASSERT_GT(low.returns.size(), 10000u);
    ASSERT_GT(high.returns.size(), 10000u);

    for (const uint32_t version : {2u, 1u}) {
        SCOPED_TRACE("bank version " + std::to_string(version));
        TempDir tmp;
        const std::string path = tmp.path + "/floor.bank";
        const std::string bytes = makeBankBytes(floorLooks(), version, version == 2 ? 16 : 8);
        writeText(path, bytes);
        writeText(path + ".json",
                  "{\"checkpoint_sha256\": \"c0ffee\", \"frame_step\": 1, \"frames_used\": 3, "
                  "\"bank_sha256\": \"" +
                      sha256Hex(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size()) +
                      "\"}");
        SemanticModelConfig config;
        config.model = "bank";
        config.bank_path = path;
        std::string error;
        std::unique_ptr<SemanticModel> model = makeSemanticModel(config, &error, &floor);
        ASSERT_NE(model, nullptr) << error;
        EXPECT_EQ(model->name(), "bank");
        EXPECT_FALSE(model->isOracle());
        const BankModel* bank_model = dynamic_cast<const BankModel*>(model.get());
        ASSERT_NE(bank_model, nullptr);
        const EvidenceBank& bank = bank_model->bank();
        EXPECT_EQ(bank.version(), static_cast<int>(version));

        MapperFrame out;
        buildMapperFrame(low, *model, &floor, 0, 0.0, out);
        ExpectedStats expected;
        addExpected(bank, floor, low, expected);
        ASSERT_EQ(out.gt.size(), static_cast<std::size_t>(expected.points));
        const double distinct_low = bank_model->stats().meanDistinctLooks();
        EXPECT_DOUBLE_EQ(distinct_low, static_cast<double>(expected.used.size()) /
                                           static_cast<double>(expected.vertices.size()));

        // The alpha of every point is the stored look that the rule names.
        for (std::size_t p = 0; p < out.gt.size(); p += 97) {
            const float* a = &out.alpha[p * 37];
            const int best = static_cast<int>(std::max_element(a, a + 37) - a);
            EXPECT_TRUE((best >= 1 && best <= 4) || (best >= 11 && best <= 14) ||
                        (best >= 21 && best <= 24))
                << best;
        }

        buildMapperFrame(high, *model, &floor, 1, 1.0, out);
        addExpected(bank, floor, high, expected);
        const BankStats& stats = bank_model->stats();
        EXPECT_EQ(stats.queries(), expected.points);
        EXPECT_EQ(stats.misses(), 0);
        EXPECT_EQ(stats.observedVertices(), static_cast<long long>(expected.vertices.size()));
        EXPECT_DOUBLE_EQ(stats.meanDistinctLooks(),
                         static_cast<double>(expected.used.size()) /
                             static_cast<double>(expected.vertices.size()));
        EXPECT_NEAR(stats.meanViewDistance(),
                    expected.view_dist_sum / static_cast<double>(expected.points), 1e-9);
        EXPECT_DOUBLE_EQ(stats.nearestLookShare(), static_cast<double>(expected.nearest) /
                                                       static_cast<double>(expected.points));
        EXPECT_GE(stats.viewDistanceQuantile(0.9), stats.viewDistanceQuantile(0.5));
        if (version == 2) {
            // The second frame brought looks that the first did not use, and
            // a look other than the nearest-range one answered some pixels.
            EXPECT_GT(stats.meanDistinctLooks(), distinct_low);
            EXPECT_GT(stats.meanDistinctLooks(), 1.5);
            EXPECT_LT(stats.nearestLookShare(), 0.9);
        }

        const std::string json = model->describeJson();
        JsonValue doc;
        ASSERT_TRUE(parseJson(json, doc, &error)) << error << "\n" << json;
        // The round-1 keys are all still there ...
        for (const char* key :
             {"model", "is_oracle", "stage", "bank_file", "bank_sha256", "bank_bytes", "bank_json",
              "checkpoint_sha256", "frame_step", "frames_used", "vertices", "vertices_with_view",
              "slots", "top_classes", "miss_alpha", "points", "misses", "fallback_vertex",
              "pixels_without_triangle", "miss_rate", "fallback_vertex_rate", "angle_gap_mean_deg",
              "angle_gap_p90_deg", "range_gap_mean_m"}) {
            EXPECT_NE(doc.find(key), nullptr) << key;
        }
        EXPECT_EQ(doc.find("bank_json")->string, "match");
        EXPECT_EQ(doc.find("stage")->string, version == 2 ? "M2v" : "M2");
        EXPECT_EQ(doc.find("slots")->number, version == 2 ? 16.0 : 8.0);
        // ... and the multi-look ones are new.
        EXPECT_EQ(doc.find("bank_version")->number, static_cast<double>(version));
        EXPECT_NE(doc.find("lookup")->string.find(version == 2 ? "view space" : "direction"),
                  std::string::npos);
        EXPECT_NE(doc.find("view_distance")->string.find("45"), std::string::npos);
        EXPECT_DOUBLE_EQ(doc.find("stored_looks_mean")->number, 3.0);
        EXPECT_NEAR(doc.find("view_dist_mean")->number, stats.meanViewDistance(), 1e-4);
        EXPECT_NEAR(doc.find("view_dist_p90")->number, stats.viewDistanceQuantile(0.9), 1e-4);
        EXPECT_NEAR(doc.find("nearest_look_share")->number, stats.nearestLookShare(), 1e-6);
        EXPECT_EQ(doc.find("vertices_observed")->number,
                  static_cast<double>(expected.vertices.size()));
        EXPECT_NEAR(doc.find("distinct_looks_mean")->number, stats.meanDistinctLooks(), 1e-4);
        EXPECT_EQ(json.find(tmp.path), std::string::npos);  // no directory in the result
        // Describing the model twice gives the same text.
        EXPECT_EQ(model->describeJson(), json);
    }
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
