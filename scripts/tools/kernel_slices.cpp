// Build (from the workspace root, after catkin_make built libhesfm_core):
//   g++ -std=c++17 -O2 -fopenmp -Idevel/include -Isrc/hesfm/include -I/opt/ros/noetic/include -isystem /usr/include/eigen3 \
//       src/hesfm/scripts/tools/kernel_slices.cpp -Ldevel/lib -lhesfm_core -Wl,-rpath,devel/lib -o kernel_slices
// Kernel weight of ONE real primitive, as the shipped map update applies it (figure data).
// Links devel/lib/libhesfm_core.so and loads the YAML the RELLIS-3D runs used, so every
// kernel setting below is the code's own; only the three switches named in each case differ.
//
// For a single primitive on an empty map, cell score h^c = kappa * log(p^c / p0) for the
// primitive's class c (Eq. dirichlet_update), so kappa = h^c / log(p^c / p0).
//
// usage: kernel_slices <config.yaml> <primitives.csv> <row id> <out.csv>
#include "hesfm/config.h"
#include "hesfm/semantic_map.h"
#include "hesfm/adaptive_kernel.h"
#include <cstdio>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
using namespace hesfm;

static bool readPrimitive(const std::string& path, int want, GaussianPrimitive& g) {
  std::ifstream f(path); std::string line; std::getline(f, line);
  while (std::getline(f, line)) {
    std::stringstream ss(line); std::string tok; std::vector<double> v;
    while (std::getline(ss, tok, ',')) v.push_back(std::stod(tok));
    if (static_cast<int>(v[0]) != want) continue;
    g.centroid = Vector3d(v[1], v[2], v[3]);
    g.covariance << v[4], v[5], v[6], v[5], v[7], v[8], v[6], v[8], v[9];
    g.semantic_class = static_cast<int>(v[10]);
    g.uncertainty = v[11]; g.conflict = v[12]; g.fractional_anisotropy = v[13];
    return true;
  }
  return false;
}

int main(int argc, char** argv) {
  if (argc < 5) { std::fprintf(stderr, "usage: %s cfg.yaml prims.csv id out.csv\n", argv[0]); return 2; }
  HESFMConfig base;
  if (!base.loadFromYAML(argv[1])) { std::fprintf(stderr, "cannot load %s\n", argv[1]); return 1; }
  GaussianPrimitive g0;
  if (!readPrimitive(argv[2], std::atoi(argv[3]), g0)) { std::fprintf(stderr, "no primitive %s\n", argv[3]); return 1; }
  const int K = base.map.num_classes, c = g0.semantic_class;
  const double p0 = 1.0 / K, pc = 0.7, po = (1.0 - pc) / (K - 1);
  g0.class_probabilities.assign(K, po); g0.class_probabilities[c] = pc;
  std::ofstream out(argv[4]);
  out << "case,x,y,z,kappa\n";
  struct Case { const char* name; bool use_fa; const char* gate; bool zero_fa; };
  const Case cases[] = {{"isotropic", true, "none", true},      // g_j = 0: sphere of equal mean extent
                        {"raw", false, "fa", false},           // E2-BKI configuration (tab. kernel_ladder)
                        {"ours", true, "none", false}};        // shipped: g_j = FA_j
  for (const Case& k : cases) {
    HESFMConfig cfg = base;
    cfg.kernel.use_fa_gating = k.use_fa;
    cfg.kernel.anisotropy_gate = k.gate;
    AdaptiveKernel kernel(cfg.kernel);
    GaussianPrimitive g = g0;
    // kernelCovariance() uses the cached FA only when it is > 0 and otherwise recomputes it from the
    // covariance, so the g_j = 0 end is reached with a vanishing positive FA, not with 0.
    if (k.zero_fa) g.fractional_anisotropy = 1e-9;
    MapConfig mc = cfg.map;
    mc.resolution = 0.05;                                       // fine sampling of the same kernel
    mc.origin_x = g.centroid.x() - 4.0; mc.origin_y = g.centroid.y() - 4.0; mc.origin_z = g.centroid.z() - 2.0;
    mc.size_x = mc.size_y = 8.0; mc.size_z = 4.0;
    mc.evidential_ema_decay = 1.0;
    SemanticMap map(mc);
    map.update(std::vector<GaussianPrimitive>{g}, kernel);
    const double den = std::log(pc / p0);
    size_t n = 0; double zc = g.centroid.z();
    for (const auto& cell : map.getOccupiedCells()) {
      const double kap = cell.state.log_odds[c] / den;
      out << k.name << ',' << cell.position.x() << ',' << cell.position.y() << ',' << cell.position.z() << ',' << kap << '\n';
      ++n;
    }
    double ls = kernel.effectiveLengthScale(g.covariance, g.covariance.trace(), g.uncertainty);
    std::printf("%-9s FA=%.3f ell=%.3f cells=%zu (z slice at %.2f)\n", k.name, g.fractional_anisotropy, ls, n, zc);
  }
  return 0;
}
