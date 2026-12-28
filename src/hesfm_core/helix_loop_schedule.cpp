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

double HelixLoopSchedule::lasts(std::size_t offer, double time) const {
    if (input_.loops_wear) {
        return entry(lasts_[offer], time / input_.step);
    }
    const double x = input_.wear * time;
    return x > 1e-9 ? -std::expm1(-x) / input_.wear : time;
}

double HelixLoopSchedule::paceAt(double left) const {
    return 1.0 - input_.decline + input_.decline * (input_.time_left > 0.0 ? left / input_.time_left : 1.0);
}

double HelixLoopSchedule::surfaceLeft(double left) const {
    const double r = std::max(left, 0.0);
    return 0.5 * r * input_.rate * (paceAt(r) + paceAt(0.0));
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
    fresh.since = input_.since;
    const std::size_t n = static_cast<std::size_t>(
        std::max(std::ceil(input_.time_left / input_.step - 1e-9), 1.0));
    // Entry by entry; infinity keeps an entry from using the ones after it.
    loss_.assign(input_.offers.size(), std::vector<double>(n + 1, std::numeric_limits<double>::infinity()));
    for (std::vector<double>& of_offer : loss_) {
        of_offer.front() = 0.0;
    }
    lasts_.assign(input_.offers.size(), std::vector<double>(input_.loops_wear ? n + 1 : 1, 0.0));
    std::vector<Decision> path;
    std::vector<Best> value;
    for (std::size_t i = 1; i <= n; ++i) {
        walk(fresh, static_cast<double>(i) * input_.step, path);
        solve(path, 0.0, input_.loops_wear ? input_.gone : 0.0, value);
        for (std::size_t k = 0; k < loss_.size(); ++k) {
            loss_[k][i] = value[k].loss;
            if (input_.loops_wear) {
                lasts_[k][i] = value[k].lasts;
            }
        }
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
        at.since = state.since + start - at.left;
        at.seen = seen;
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

double HelixLoopSchedule::withLoop(const Decision& at, std::size_t offer, double behind) const {
    const Offer& o = input_.offers[offer];
    const double price = entry(o.price, at.since / input_.step);
    const double loop = std::min(price, at.left);
    const double then = at.left - loop;
    const double closed = std::min(std::max(price + entry(o.late, at.since / input_.step), 0.0), at.left);
    // What the loop leaves lost makes a difference for a while. When this has
    // worn off, the usual share of the surface is out of tolerance.
    const double matters = lasts(offer, then);
    double loss = at.total + at.lost * loop + delayLoss(loop, at.left, behind) + at.stays * matters +
                  (1.0 - input_.usable) * at.seen * (then - matters) + std::max(at.lost - at.stays, 0.0) * (closed - loop);
    if (then > 1e-9) {
        // The table is for an exploration that is not late, with a lower rate.
        // Compared at two thirds of the time: the mean, weighted with the time left.
        const double centre = 2.0 / 3.0 * then;
        loss += entry(loss_[offer], then / input_.step) * paceAt(centre + loop + behind) / paceAt(centre);
    }
    return loss;
}

HelixLoopSchedule::Best HelixLoopSchedule::drawn(const std::vector<Best>& value) const {
    Best mean;
    double none = 1.0;
    for (std::size_t k = 0; k < input_.offers.size(); ++k) {
        const double chance = input_.offers[k].chance;
        mean.loss += chance * value[k].loss;
        mean.when += chance * value[k].when;
        mean.lasts += chance * value[k].lasts;
        none -= chance;
    }
    mean.loss += none * value.back().loss;
    mean.when += none * value.back().when;
    mean.lasts += none * value.back().lasts;
    return mean;
}

double HelixLoopSchedule::staysFor(double seconds) const {
    return input_.stay > 0.0 ? std::exp(-seconds / input_.stay) : 0.0;
}

void HelixLoopSchedule::goOn(std::vector<Best>& value) const {
    const Best mean = drawn(value);
    const double same = staysFor(input_.step);
    for (Best& v : value) {
        v.loss = mean.loss + same * (v.loss - mean.loss);
        v.when = mean.when + same * (v.when - mean.when);
        v.lasts = mean.lasts + same * (v.lasts - mean.lasts);
    }
}

void HelixLoopSchedule::solve(const std::vector<Decision>& path, double behind, double gone, std::vector<Best>& value) const {
    // Backwards from the end, where no loop is any use.
    Best end;
    end.loss = path.back().total;
    end.when = path.front().left;
    end.lasts = path.front().left;
    value.assign(input_.offers.size() + 1, end);
    for (std::size_t i = path.size() - 1; i-- > 0;) {
        goOn(value);
        for (std::size_t k = 0; k < input_.offers.size(); ++k) {
            Best then;
            then.loss = withLoop(path[i], k, behind);
            then.when = path.front().left - path[i].left;
            if (input_.loops_wear) {
                const double loop = std::min(entry(input_.offers[k].price, path[i].since / input_.step), path[i].left);
                const double closed = then.when + loop;
                then.lasts = closed + std::exp(-input_.wear * closed) * lasts(k, path[i].left - loop);
            }
            if (then.loss + gone * then.lasts < value[k].loss + gone * value[k].lasts) {
                value[k] = then;
            }
        }
    }
}

HelixLoopSchedule::Best HelixLoopSchedule::best(const State& state, double left, int offer, double since) const {
    static thread_local std::vector<Decision> path;
    static thread_local std::vector<Best> value;
    walk(state, left, path);
    solve(path, state.behind, 0.0, value);
    Best out = drawn(value);
    if (offer != kUnknown) {
        const Best& now = offer == kNone ? value.back() : value[static_cast<std::size_t>(offer)];
        const double same = since > 0.0 ? staysFor(since) : 1.0;
        out.loss += same * (now.loss - out.loss);
        out.when += same * (now.when - out.when);
        out.lasts += same * (now.lasts - out.lasts);
    }
    return out;
}

std::vector<std::pair<double, double>> HelixLoopSchedule::limits(const State& state, double left) const {
    // The price at which taking the loop and going on are worth the same. What
    // going on is worth depends on this price too, since it may stay. So the
    // program gets many more offers, which are never drawn.
    // They close their loop after the delay as the others do, or after the same
    // share of it.
    constexpr int kPrices = 25;
    Input input = input_;
    double chances = 0.0, late = 0.0, mean = 0.0;
    for (const Offer& offer : input_.offers) {
        if (const double price = entry(offer.price, state.since / input_.step); std::isfinite(price)) {
            late += offer.chance * entry(offer.late, state.since / input_.step);
            mean += offer.chance * price;
            chances += offer.chance;
        }
    }
    const std::size_t first = input.offers.size();
    for (int k = 0; k < kPrices; ++k) {
        const double price = 0.2 * k * k;
        input.offers.push_back({{price}, 0.0, {late < 0.0 ? late * price / std::max(mean, 1e-9) : late / std::max(chances, 1e-9)}});
    }
    HelixLoopSchedule program;
    program.set(input);
    std::vector<Decision> path;
    program.walk(state, left, path);
    std::vector<Best> value(input.offers.size() + 1);
    for (Best& v : value) {
        v.loss = path.back().total;
    }
    std::vector<std::pair<double, double>> out(path.size() - 1);
    for (std::size_t i = path.size() - 1; i-- > 0;) {
        program.goOn(value);
        double limit = -1.0, before = 0.0;
        for (std::size_t k = 0; k < input.offers.size(); ++k) {
            const double gain = value[k].loss - program.withLoop(path[i], k, state.behind);
            if (k >= first && limit < 0.0 && !(gain > 0.0)) {
                const double low = k > first ? input.offers[k - 1].price.front() : 0.0;
                limit = k > first ? low + (input.offers[k].price.front() - low) * before / (before - gain) : 0.0;
            }
            before = gain;
            value[k].loss -= std::max(gain, 0.0);
        }
        out[i] = {path.front().left - path[i].left, std::min(limit < 0.0 ? input.offers.back().price.front() : limit, path[i].left)};
    }
    return out;
}

}  // namespace hesfm
