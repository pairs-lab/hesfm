/**
 * @file helix_loop_schedule.cpp
 * @brief When is the next loop closure due, and what may it cost?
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
    const std::size_t n = static_cast<std::size_t>(
        std::max(std::ceil(input_.time_left / input_.step - 1e-9), 1.0));
    // Entry by entry; infinity keeps an entry from using the ones after it.
    loss_.assign(n + 1, std::numeric_limits<double>::infinity());
    loss_.front() = 0.0;
    for (std::size_t i = 1; i <= n; ++i) {
        loss_[i] = best(fresh, static_cast<double>(i) * input_.step).loss;
    }
}

void HelixLoopSchedule::walk(const State& state, double left, std::vector<Decision>& out) const {
    out.clear();
    const double start = std::min(std::max(left, 0.0), input_.time_left);
    Decision at;
    at.left = start;
    at.lost = state.lost;
    double seen = state.recent;
    for (;;) {
        const double x = (start - at.left) / input_.step;
        const double kept = state.kept.empty() ? 1.0 : entry(state.kept, x - 1.0);
        at.stays = (state.stays.empty() ? 0.0 : entry(state.stays, x)) + seen * (1.0 - kept);
        out.push_back(at);
        if (at.left <= 1e-9) {
            return;
        }
        const double next = input_.step * std::max(std::ceil(at.left / input_.step - 1.0 - 1e-9), 0.0);
        const double dt = at.left - next;
        const double fresh = surfaceLeft(at.left + state.behind) - surfaceLeft(next + state.behind);
        const double sure = state.sure.empty() ? 1.0 : entry(state.sure, x + 0.5 * dt / input_.step - 0.5);
        at.total += dt * (at.lost + 0.5 * fresh * (1.0 - sure));
        at.lost += fresh * (1.0 - sure);
        seen += fresh;
        at.left = next;
    }
}

double HelixLoopSchedule::withLoop(const Decision& at, double price, double late, double behind) const {
    const double loop = std::min(price, at.left);
    const double then = at.left - loop;
    double loss = at.total + at.lost * loop + delayLoss(loop, at.left, behind) + at.stays * then +
                  std::max(at.lost - at.stays, 0.0) * std::min(late, then);
    if (then > 1e-9) {
        // The table is for an exploration that is not late, with a lower rate.
        // Compared at two thirds of the time: the mean, weighted with the time left.
        const double centre = 2.0 / 3.0 * then;
        loss += entry(loss_, then / input_.step) * rateAt(centre + loop + behind) / rateAt(centre);
    }
    return loss;
}

HelixLoopSchedule::Best HelixLoopSchedule::best(const State& state, double left) const {
    static thread_local std::vector<Decision> path;
    walk(state, left, path);
    // Backwards from the end, where no loop is any use.
    Best out;
    out.loss = path.back().total;
    out.when = path.front().left;
    for (std::size_t i = path.size() - 1; i-- > 0;) {
        Best now = out;
        for (const Offer& offer : input_.offers) {
            const double loss = withLoop(path[i], offer.price, offer.late, state.behind);
            if (loss < out.loss) {
                now.loss += offer.chance * (loss - out.loss);
                now.when += offer.chance * (path.front().left - path[i].left - out.when);
            }
        }
        out = now;
    }
    return out;
}

std::vector<std::pair<double, double>> HelixLoopSchedule::limits(const State& state, double left) const {
    std::vector<Decision> path;
    walk(state, left, path);
    std::vector<std::pair<double, double>> out(path.size() - 1);
    double chances = 0.0, late = 0.0;
    for (const Offer& offer : input_.offers) {
        late += offer.chance * offer.late;
        chances += offer.chance;
    }
    late /= std::max(chances, 1e-9);
    double later = path.back().total;
    for (std::size_t i = path.size() - 1; i-- > 0;) {
        // The price at which taking the loop and going on are worth the same.
        double low = 0.0, high = path[i].left;
        if (withLoop(path[i], 0.0, late, state.behind) < later) {
            for (int k = 0; k < 30; ++k) {
                const double middle = 0.5 * (low + high);
                (withLoop(path[i], middle, late, state.behind) < later ? low : high) = middle;
            }
        }
        out[i] = {path.front().left - path[i].left, low};
        double now = later;
        for (const Offer& offer : input_.offers) {
            now += offer.chance * std::min(withLoop(path[i], offer.price, offer.late, state.behind) - later, 0.0);
        }
        later = now;
    }
    return out;
}

}  // namespace hesfm
