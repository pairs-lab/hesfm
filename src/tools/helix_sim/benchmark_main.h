/**
 * @file benchmark_main.h
 * @brief The command line of helix_sim_benchmark as a library function.
 * @author Anonymous Authors
 * @date 2026
 *
 * The stock binary (src/tools/helix_sim_benchmark_main.cpp) is only
 *
 *     int main(int argc, char** argv) { return helix_sim::benchmarkMain(argc, argv); }
 *
 * A binary that adds policies registers them with registerPolicy()
 * (policies.h) and then calls benchmarkMain(): every subcommand, option and
 * output stays the same, and `run --policy <name>` finds the new names.
 */

#ifndef HESFM_HELIX_SIM_BENCHMARK_MAIN_H
#define HESFM_HELIX_SIM_BENCHMARK_MAIN_H

namespace helix_sim {

/// helix_sim_benchmark <subcommand> [options] (see helix_sim_benchmark.cpp).
/// Returns the process exit code.
int benchmarkMain(int argc, char** argv);

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_BENCHMARK_MAIN_H
