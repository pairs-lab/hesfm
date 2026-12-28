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
 * the surface seen in the x seconds between them is usable afterwards. This
 * makes a difference for a while only, because later loop closures bring some
 * of the rest back and move other parts of the map. A loop also delays the
 * exploration by its price in seconds, and with it all the surface that is
 * still to come. And it is closed only when the robot sees the old place, some
 * time after it decided to.
 *
 * The price changes along the way. While the robot explores it flies away from
 * what it knows, so a loop closure costs more the longer the last one is ago.
 * And an old place may lie next to the path or far behind the robot. So at
 * every decision the robot gets an offer, a loop closure for the price of this
 * moment, and takes it or explores on and gets another one. Nobody knows the
 * later offers, but the mission so far has seen many. The offer at hand stays
 * for a while, and then the next one is drawn from those.
 *
 * Against a flight that never stops exploring and loses nothing, the loss of a
 * mission in usable surface x time is
 *     the surface that has been seen and is not usable, integrated over time,
 *   + price x surface still to come, for every loop,
 * and the rule with the least expected loss follows from a dynamic program
 * over the time left. It is a price limit that rises while the robot explores:
 * soon after a loop only a free one is taken, later one that costs more. When
 * all offers cost p + c t at t seconds after the last loop, a loop brings back
 * everything and a constant share q of the new surface is lost before it, the
 * next loop is due about
 *     sqrt(2 p time_left / ((1 + c) ((1 + 2 c) q - c)))
 * seconds after the last one, a square-root law as for checkpoints of a long
 * computation. A price that grows slowly (c far below q) changes little, because
 * nobody saves this part by waiting. With much time left this interval would
 * be longer than the time after which a loop cannot repair the map any more,
 * and that time sets the pace.
 */

#ifndef HESFM_HELIX_LOOP_SCHEDULE_H
#define HESFM_HELIX_LOOP_SCHEDULE_H

#include <utility>
#include <vector>

namespace hesfm {

class HelixLoopSchedule {
public:
    /// What a loop closure costs at a decision, against the time since the robot
    /// knew its place. Both tables have the entries 0, step, 2 step, ...
    struct Offer {
        std::vector<double> price{0.0};  ///< [s] by which it delays the exploration, infinity: there is none
        double chance = 1.0;             ///< that a later decision has this offer
        std::vector<double> late{0.0};   ///< [s] from the end of this delay until the loop is closed, negative: before it
    };

    struct Input {
        double time_left = 0.0;   ///< [s]
        double rate = 0.0;        ///< new surface per second now [units/s]
        double decline = 1.0;     ///< share of the rate that is gone when the mission ends

        // ---- the later loops, all alike but for their price ----
        double step = 1.0;        ///< [s] between two decisions, and between the entries of the tables
        double since = 0.0;       ///< [s] a loop is ago when the exploration goes on after it
        std::vector<Offer> offers;  ///< chances add up to one, or to less when a decision may have none
        double stay = 0.0;          ///< [s] for which an offer stays on average; 0: every decision has a new one
        std::vector<double> fresh;  ///< a(t) after a loop at t = step/2, 3 step/2, ...
        std::vector<double> kept;   ///< k(x) for x = step, 2 step, ...
        double wear = 0.0;          ///< [1/s] rate at which it wears off what a loop left lost and what not; 0: never
        bool loops_wear = false;    ///< later loops do this, each one for the time since the one before; false: time does
        double gone = 0.0;          ///< surface that the loops so far left lost [units], later ones bring it back as well
        double usable = 1.0;        ///< share of the surface that is usable long after its first loop
    };

    /// Where the schedule starts from.
    struct State {
        double lost = 0.0;          ///< surface out of tolerance now [units]
        double recent = 0.0;        ///< surface seen just now [units]: k(x) holds for it as well
        double behind = 0.0;        ///< [s] by which the exploration is late: its rate is the one of
                                    ///< this much more time left
        double since = 0.0;         ///< [s] since the robot knew its place as well as after a later loop
        std::vector<double> sure;   ///< as Input::fresh, from now on
        std::vector<double> kept;   ///< as Input::kept, for a loop x seconds from now
        std::vector<double> stays;  ///< older surface still lost after a loop 0, step, 2 step, ... from now
    };

    /// The offer that was there last, where it is no index of Input::offers.
    static constexpr int kNone = -1;
    static constexpr int kUnknown = -2;

    struct Best {
        double loss = 0.0;   ///< expected [units s]
        double when = 0.0;   ///< [s] until the next loop, expected; the time left when there is none
        double lasts = 0.0;  ///< [s] for which it makes a difference what is lost now, expected, when only loops wear it off
    };

    void set(const Input& input);
    const Input& input() const { return input_; }

    /// New surface expected in the last `left` seconds of an exploration that
    /// is not late [units].
    double surfaceLeft(double left) const;
    /// Loss when the exploration stops for `delay` seconds, `left` before the end.
    double delayLoss(double delay, double left, double behind = 0.0) const;

    /// Least expected loss over the last `left` seconds from this state, when
    /// `offer` was there `since` seconds ago. Entries of a table that are
    /// missing are those of its end.
    Best best(const State& state, double left, int offer = kUnknown, double since = 0.0) const;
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
        double seen = 0.0;   ///< surface since the last loop
        double since = 0.0;  ///< [s] since the robot knew its place
    };
    void walk(const State& state, double left, std::vector<Decision>& out) const;
    /// Loss of the mission when this offer is taken at `at`.
    double withLoop(const Decision& at, std::size_t offer, double behind) const;
    /// Mean over a new draw of the offer; the last entry of `value` is for none.
    Best drawn(const std::vector<Best>& value) const;
    double staysFor(double seconds) const;  ///< probability that an offer does
    /// From what is expected at the next decision, per offer that it has, to
    /// what the robot expects now when it goes on.
    void goOn(std::vector<Best>& value) const;
    /// What is expected at the first decision of `path`, per offer that it has.
    /// The loops also bring back what is `gone`, which is no part of the loss.
    void solve(const std::vector<Decision>& path, double behind, double gone, std::vector<Best>& value) const;

    double entry(const std::vector<double>& table, double x) const;  ///< table[x], interpolated
    /// [s] in the `time` after a loop with this offer for which surface that it left lost is worse off than the rest, on average.
    double lasts(std::size_t offer, double time) const;
    double paceAt(double left) const;  ///< rate of the exploration then, as a share of the one now
    Input input_;
    std::vector<std::vector<double>> loss_;  ///< [offer][i]: least loss with i steps left, just after this loop
    std::vector<std::vector<double>> lasts_;  ///< and Best::lasts of this rule
};

}  // namespace hesfm

#endif  // HESFM_HELIX_LOOP_SCHEDULE_H
