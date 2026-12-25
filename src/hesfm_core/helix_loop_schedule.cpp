/**
 * @file helix_loop_schedule.cpp
 * @brief When is the next loop closure due?
 * @author Anonymous Authors
 * @date 2026
 */

#include "hesfm/helix_loop_schedule.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace hesfm {

double HelixLoopSchedule::entry(const std::vector<double>& table, double x) const {
    const double at = std::max(x, 0.0);
    const std::size_t i = static_cast<std::size_t>(at);
    if (i + 1 >= table.size()) {
        return table.back();
    }
    const double w = at - static_cast<double>(i);
    return w < 1e-9 ? table[i] : (1.0 - w) * table[i] + w * table[i + 1];
}

double HelixLoopSchedule::rateAt(double left) const {
    const double share = input_.time_left > 0.0 ? left / input_.time_left : 1.0;
    return input_.rate * (1.0 - input_.decline + input_.decline * share);
}

double HelixLoopSchedule::surfaceLeft(double left) const {
    const double r = std::max(left, 0.0);
    return 0.5 * r * (rateAt(r) + rateAt(0.0));
}

double HelixLoopSchedule::delayLoss(double delay, double left, double behind) const {
    // All surface of the time left comes `delay` later (at the end: never).
    const double stop = std::min(delay, std::max(left, 0.0));
    return stop * (surfaceLeft(left + behind) - surfaceLeft(behind + 0.5 * stop));
}

void HelixLoopSchedule::set(const Input& input) {
    input_ = input;
    input_.step = std::max(input_.step, 1e-3);
    State fresh;
    fresh.sure = input_.fresh;
    fresh.kept = input_.kept;
    fresh.price = input_.price;
    const std::size_t n = static_cast<std::size_t>(
        std::max(std::ceil(input_.time_left / input_.step - 1e-9), 1.0));
    // Entry by entry; infinity keeps an entry from using the ones after it.
    loss_.assign(n + 1, std::numeric_limits<double>::infinity());
    loss_.front() = 0.0;
    for (std::size_t i = 1; i <= n; ++i) {
        loss_[i] = best(fresh, static_cast<double>(i) * input_.step).loss;
    }
}

HelixLoopSchedule::Best HelixLoopSchedule::best(const State& state, double left,
                                                std::vector<std::pair<double, double>>* curve) const {
    Best out;
    out.loss = std::numeric_limits<double>::infinity();
    const double start = std::min(std::max(left, 0.0), input_.time_left);
    const std::vector<double>& price = state.price.empty() ? input_.price : state.price;
    double t = start;          // time left
    double total = 0.0;        // loss so far
    double lost = state.lost;  // surface out of tolerance
    double seen = state.recent;
    for (bool more = true; more;) {
        more = t > 1e-9;
        // The next loop now; at the end of the mission this is none at all.
        const double x = start - t;
        const double loop = std::min(price.empty() ? 0.0 : entry(price, x / input_.step), t);
        const double then = t - loop;
        const double kept = state.kept.empty() ? 1.0 : entry(state.kept, x / input_.step - 1.0);
        const double stays = (state.stays.empty() ? 0.0 : entry(state.stays, x / input_.step)) + seen * (1.0 - kept);
        double with_loop = total + lost * loop + delayLoss(loop, t, state.behind) + stays * then;
        if (then > 1e-9) {
            // The table is for an exploration that is not late, with a lower rate.
            // Compared at two thirds of the time: the mean, weighted with the time left.
            const double centre = 2.0 / 3.0 * then;
            with_loop += entry(loss_, then / input_.step) * rateAt(centre + loop + state.behind) / rateAt(centre);
        }
        if (curve != nullptr) {
            curve->emplace_back(x, with_loop);
        }
        if (with_loop < out.loss) {
            out.loss = with_loop;
            out.when = x;
        }
        if (more) {
            const double next = input_.step * std::max(std::ceil(t / input_.step - 1.0 - 1e-9), 0.0);
            const double dt = t - next;
            const double fresh = surfaceLeft(t + state.behind) - surfaceLeft(next + state.behind);
            const double sure = state.sure.empty() ? 1.0 : entry(state.sure, (x + 0.5 * dt) / input_.step - 0.5);
            total += dt * (lost + 0.5 * fresh * (1.0 - sure));
            lost += fresh * (1.0 - sure);
            seen += fresh;
            t = next;
        }
    }
    return out;
}

}  // namespace hesfm
