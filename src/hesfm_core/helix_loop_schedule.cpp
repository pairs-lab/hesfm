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

namespace {

/// Entry at time t of a table with values at step/2, 3 step/2, ...
double at(const std::vector<double>& table, double step, double t) {
    if (table.empty()) {
        return 1.0;
    }
    const double x = std::max(t / step - 0.5, 0.0);
    const std::size_t i = static_cast<std::size_t>(x);
    if (i + 1 >= table.size()) {
        return table.back();
    }
    const double w = x - static_cast<double>(i);
    return (1.0 - w) * table[i] + w * table[i + 1];
}

}  // namespace

double HelixLoopSchedule::surfaceLeft(double left) const {
    const double r = std::min(std::max(left, 0.0), input_.time_left);
    const double fall = input_.time_left > 0.0 ? 0.5 * r / input_.time_left : 0.0;
    return input_.rate * r * (1.0 - input_.decline + input_.decline * fall);
}

double HelixLoopSchedule::knownTime(double left) const {
    const double r = std::min(std::max(left, 0.0), input_.time_left);
    const double fall = input_.time_left > 0.0 ? r / (3.0 * input_.time_left) : 0.0;
    return (input_.known + surfaceLeft(input_.time_left)) * r -
           0.5 * input_.rate * r * r * (1.0 - input_.decline + input_.decline * fall);
}

double HelixLoopSchedule::afterLoop(double left) const {
    const double x = std::max(left, 0.0) / input_.step;
    const std::size_t i = static_cast<std::size_t>(x);
    if (i + 1 >= after_.size()) {
        return after_.back();
    }
    const double w = x - static_cast<double>(i);
    return w < 1e-9 ? after_[i] : (1.0 - w) * after_[i] + w * after_[i + 1];
}

void HelixLoopSchedule::set(const Input& input) {
    input_ = input;
    input_.step = std::max(input_.step, 1e-3);
    input_.loop_share = std::min(input_.loop_share, input_.share);
    const int n = static_cast<int>(std::ceil(input_.time_left / input_.step - 1e-9)) + 1;
    // Entry by entry; infinity keeps an entry from using the ones after it.
    after_.assign(static_cast<std::size_t>(std::max(n, 2)), std::numeric_limits<double>::infinity());
    after_.front() = 0.0;
    for (std::size_t i = 1; i < after_.size(); ++i) {
        after_[i] = least(0.0, input_.fresh, static_cast<double>(i) * input_.step, input_.loop_share, nullptr,
                          nullptr);
    }
}

double HelixLoopSchedule::least(double lost, const std::vector<double>& sure, double left, double level,
                                double* when, std::vector<std::pair<double, double>>* curve) const {
    const double start = std::min(std::max(left, 0.0), input_.time_left);
    double t = start;      // time left
    double total = 0.0;    // lost so far
    double best = std::numeric_limits<double>::infinity();
    for (bool more = true; more;) {
        // The next loop now. What it does not bring back is lost for good.
        const double then = std::max(t - input_.loop_time, 0.0);
        const double with_loop = total + lost * (t - then) +
                                 input_.loop_share * input_.loop_time * surfaceLeft(t) + afterLoop(then) +
                                 (level - input_.loop_share) * knownTime(then);
        if (curve != nullptr) {
            curve->emplace_back(start - t, with_loop);
        }
        if (with_loop < best) {
            best = with_loop;
            if (when != nullptr) {
                *when = start - t;
            }
        }
        more = t > 1e-9;
        if (more) {
            const double next = input_.step * std::max(std::ceil(t / input_.step - 1.0 - 1e-9), 0.0);
            const double dt = t - next;
            const double usable = at(sure, input_.step, start - t + 0.5 * dt);
            const double gone = (surfaceLeft(t) - surfaceLeft(next)) * std::max(level - usable, 0.0);
            total += dt * (lost + 0.5 * gone);
            lost += gone;
            t = next;
        }
    }
    return best;
}

}  // namespace hesfm
