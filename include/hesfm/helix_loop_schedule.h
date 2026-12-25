/**
 * @file helix_loop_schedule.h
 * @brief When is the next loop closure due, and what may it cost?
 * @author Anonymous Authors
 * @date 2026
 *
 * A robot explores and drifts. Surface seen t seconds after a loop closure is
 * within the tolerance with a falling probability a(t). The next loop closure
 * brings most of it back, but not all: the pose of the robot is known again,
 * the poses halfway between two loop closures are not. Only a share k(x) of
 * the surface seen in the x seconds between them is usable afterwards, and
 * the rest is lost for good. A loop also delays the exploration by its price
 * in seconds, and with it all the surface that is still to come. And it is
 * closed only when the robot sees the old place, some time after it decided to.
 *
 * The price changes along the way. An old place may lie next to the path or
 * far behind the robot. So at every decision the robot gets an offer, a loop
 * closure for the price of this moment, and takes it or explores on and gets
 * another one. Nobody knows the later offers, but the mission so far has seen
 * many, and the later ones are taken to be drawn from them.
 *
 * Against a flight that never stops exploring and loses nothing, the loss of a
 * mission in usable surface x time is
 *     the surface that has been seen and is not usable, integrated over time,
 *   + price x surface still to come, for every loop,
 * and the rule with the least expected loss follows from a dynamic program
 * over the time left. It is a price limit that rises while the robot explores:
 * soon after a loop only a free one is taken, later one that costs more. When
 * all offers are the same, a loop brings back everything and a constant share
 * q of the new surface is lost before it, the next loop is due about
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
    /// What a loop closure costs at a decision.
    struct Offer {
        double price = 0.0;   ///< [s] by which it delays the exploration
        double chance = 1.0;  ///< that a later decision has this offer
        double late = 0.0;    ///< [s] from the end of this delay until the loop is closed
    };

    struct Input {
        double time_left = 0.0;   ///< [s]
        double rate = 0.0;        ///< new surface per second now [units/s]
        double decline = 1.0;     ///< share of the rate that is gone when the mission ends

        // ---- the later loops, all alike but for their price ----
        double step = 1.0;        ///< [s] between two decisions, and between the entries of the tables
        std::vector<Offer> offers;  ///< chances add up to one, or to less when a decision may have none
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
    };

    struct Best {
        double loss = 0.0;   ///< expected [units s]
        double when = 0.0;   ///< [s] until the next loop, expected; the time left when there is none
    };

    void set(const Input& input);
    const Input& input() const { return input_; }

    /// New surface expected in the last `left` seconds of an exploration that
    /// is not late [units].
    double surfaceLeft(double left) const;
    /// Loss when the exploration stops for `delay` seconds, `left` before the end.
    double delayLoss(double delay, double left, double behind = 0.0) const;

    /// Least expected loss over the last `left` seconds from this state.
    /// Entries of a table that are missing are those of its end.
    Best best(const State& state, double left) const;
    /// The most that a loop may cost [s] at every later decision (seconds from
    /// now, price), as long as none was taken.
    std::vector<std::pair<double, double>> limits(const State& state, double left) const;

private:
    /// The robot at one decision when it took no loop since the start.
    struct Decision {
        double left = 0.0;   ///< [s] until the end
        double total = 0.0;  ///< loss so far
        double lost = 0.0;   ///< surface out of tolerance
        double stays = 0.0;  ///< still so after a loop now
    };
    void walk(const State& state, double left, std::vector<Decision>& out) const;
    /// Loss of the mission when this loop is taken at `at`.
    double withLoop(const Decision& at, double price, double late, double behind) const;

    double entry(const std::vector<double>& table, double x) const;  ///< table[x], interpolated
    double rateAt(double left) const;
    Input input_;
    std::vector<double> loss_;  ///< least loss with i steps left, just after a loop
};

}  // namespace hesfm

#endif  // HESFM_HELIX_LOOP_SCHEDULE_H
