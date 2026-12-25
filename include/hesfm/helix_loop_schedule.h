/**
 * @file helix_loop_schedule.h
 * @brief When is the next loop closure due?
 * @author Anonymous Authors
 * @date 2026
 *
 * A robot explores and drifts. Surface seen t seconds after a loop closure is
 * within the tolerance with a falling probability a(t), and what is lost comes
 * back at the next loop. A loop delays the exploration by loop_time seconds,
 * and with it all the surface that is still to come. Closing loops too often
 * wastes the mission on them, too rarely wastes it on a map nobody can use.
 *
 * The loss of a schedule is the integral over the time left of the usable
 * surface it misses,
 *     lost surface x time it stays lost   (until the next loop)
 *   + usable share x loop_time x surface still to come   (for every loop),
 * and the least one follows from a dynamic program over the time left. When
 * exploration goes on at a constant rate and a constant share q of the new
 * surface is lost, the next loop is due about
 *     sqrt(2 share loop_time time_left / q)
 * seconds after the last one, a square-root law as for checkpoints of a long
 * computation. Loops at a fixed distance, or at a fixed uncertainty, spend a
 * constant share of any mission; with this schedule the share goes to zero.
 */

#ifndef HESFM_HELIX_LOOP_SCHEDULE_H
#define HESFM_HELIX_LOOP_SCHEDULE_H

#include <utility>
#include <vector>

namespace hesfm {

class HelixLoopSchedule {
public:
    struct Input {
        double time_left = 0.0;   ///< [s]
        double rate = 0.0;        ///< new surface per second now [units/s]
        double decline = 1.0;     ///< share of the rate that is gone when the mission ends
        double known = 0.0;       ///< surface seen so far [units]
        double share = 1.0;       ///< usable share that counts as nothing lost

        // ---- the later loops, all alike ----
        double loop_time = 0.0;   ///< [s] by which a loop delays the exploration
        double loop_share = 1.0;  ///< usable share of the known surface after it, at most `share`
        double step = 1.0;        ///< [s] between the entries of `fresh`
        std::vector<double> fresh;  ///< a(t) after a loop at t = step/2, 3 step/2, ...
    };

    void set(const Input& input);
    const Input& input() const { return input_; }

    /// New surface expected in the last `left` seconds [units].
    double surfaceLeft(double left) const;
    /// surfaceLeft(time_left) / rate [s].
    double exploringTime() const { return input_.time_left * (1.0 - 0.5 * input_.decline); }

    /// Least loss [units s] over the last `left` seconds when `lost` units
    /// miss now and surface seen from now on is usable with a(t) = `sure`
    /// (entries as in `fresh`; the last one holds for all later times).
    /// `when`: seconds until the next loop of the best schedule, or `left`
    /// when it has none. `curve`: the least loss against these seconds.
    double loss(double lost, const std::vector<double>& sure, double left, double* when = nullptr,
                std::vector<std::pair<double, double>>* curve = nullptr) const {
        return least(lost, sure, left, input_.share, when, curve);
    }

private:
    /// The loss against a usable share `level` of the known surface.
    double least(double lost, const std::vector<double>& sure, double left, double level,
                 double* when, std::vector<std::pair<double, double>>* curve) const;
    double afterLoop(double left) const;
    /// Known surface x time over the last `left` seconds [units s].
    double knownTime(double left) const;

    Input input_;
    std::vector<double> after_;  ///< least loss against loop_share, i steps left, just after a loop
};

}  // namespace hesfm

#endif  // HESFM_HELIX_LOOP_SCHEDULE_H
