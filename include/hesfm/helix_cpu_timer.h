/**
 * @file helix_cpu_timer.h
 * @brief Processor time of a scope, all threads together. Unlike the wall
 *        clock it does not depend on what else runs on the machine.
 * @author Anonymous Authors
 * @date 2026
 */

#ifndef HESFM_HELIX_CPU_TIMER_H
#define HESFM_HELIX_CPU_TIMER_H

#include <ctime>

namespace hesfm {

/// Adds the processor time [ms] of the process during its life to `ms`.
class HelixCpuTimer {
public:
    explicit HelixCpuTimer(double& ms) : ms_(ms), start_(now()) {}
    ~HelixCpuTimer() { ms_ += now() - start_; }
    HelixCpuTimer(const HelixCpuTimer&) = delete;
    HelixCpuTimer& operator=(const HelixCpuTimer&) = delete;

private:
    static double now() {
        timespec t;
        clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
        return 1e3 * static_cast<double>(t.tv_sec) + 1e-6 * static_cast<double>(t.tv_nsec);
    }
    double& ms_;
    double start_;
};

}  // namespace hesfm

#endif  // HESFM_HELIX_CPU_TIMER_H
