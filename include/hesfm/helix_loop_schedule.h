/**
 * @file helix_loop_schedule.h
 * @brief When is the next loop closure due?
 * @author Anonymous Authors
 * @date 2026
 *
 * A robot explores and drifts. Surface seen t seconds after a loop closure is
 * within the tolerance with a falling probability a(t). The next loop closure
 * brings most of it back, but not all: the pose of the robot is known again,
 * the poses halfway between two loop closures are not. Only a share k(x) of
 * the surface seen in the x seconds between them is usable afterwards, and
 * the rest is lost for good. A loop also delays the exploration by its price
 * in seconds, and with it all the surface that is still to come. The longer the
 * robot has explored, the longer is the way back, so the price grows with x.
 *
 * Against a flight that never stops exploring and loses nothing, the loss of a
 * schedule in usable surface x time is
 *     the surface that has been seen and is not usable, integrated over time,
 *   + price x surface still to come, for every loop,
 * and the least one follows from a dynamic program over the time left. When
 * every loop has the same price and brings back everything, and a constant
 * share q of the new surface is lost before it, the next loop is due about
 *     sqrt(2 price time_left / q)
 * seconds after the last one, a square-root law as for checkpoints of a long
 * computation. With much time left this interval would be longer than the
 * time after which a loop cannot repair the map any more, and that time sets
 * the pace.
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

        // ---- the later loops, all alike ----
        double step = 1.0;        ///< [s] between the entries of the tables
        std::vector<double> price;  ///< [s] by which a loop 0, step, 2 step, ... after the last one
                                    ///< delays the exploration
        std::vector<double> fresh;  ///< a(t) after a loop at t = step/2, 3 step/2, ...
        std::vector<double> kept;   ///< k(x) for x = step, 2 step, ...
    };

    /// Where the schedule starts from.
    struct State {
        double lost = 0.0;          ///< surface out of tolerance now [units]
        double recent = 0.0;        ///< surface seen just now [units]: k(x) holds for it as well
        double behind = 0.0;        ///< [s] by which the exploration is late: its rate is the one of
                                    ///< this much more time left
        std::vector<double> sure;   ///< as Input::fresh, from now on
        std::vector<double> kept;   ///< as Input::kept, for a loop x seconds from now
        std::vector<double> stays;  ///< older surface still lost after a loop 0, step, 2 step, ... from now
        std::vector<double> price;  ///< of a loop 0, step, 2 step, ... from now; empty: Input::price
    };

    struct Best {
        double loss = 0.0;   ///< [units s]
        double when = 0.0;   ///< [s] until the next loop, or the time left when there is none
    };

    void set(const Input& input);
    const Input& input() const { return input_; }

    /// New surface expected in the last `left` seconds of an exploration that
    /// is not late [units].
    double surfaceLeft(double left) const;
    /// Loss when the exploration stops for `delay` seconds, `left` before the end.
    double delayLoss(double delay, double left, double behind = 0.0) const;

    /// Least loss over the last `left` seconds from this state. Entries of a
    /// table that are missing are those of its end. `curve`: the least loss
    /// against the seconds until the next loop.
    Best best(const State& state, double left, std::vector<std::pair<double, double>>* curve = nullptr) const;

private:
    double entry(const std::vector<double>& table, double x) const;  ///< table[x], interpolated
    double rateAt(double left) const;
    Input input_;
    std::vector<double> loss_;  ///< least loss with i steps left, just after a loop
};

}  // namespace hesfm

#endif  // HESFM_HELIX_LOOP_SCHEDULE_H
