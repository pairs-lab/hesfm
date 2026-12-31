/**
 * @file helix_localizer.cpp
 * @brief Pose-graph back end of HELIX: odometry, submap registration, loop closures.
 * @author Anonymous Authors
 * @date 2026
 */

#include "hesfm/helix_localizer.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>

namespace hesfm {

namespace {

constexpr int kSignatureOffset = 512;  ///< cells to the left of a keyframe

/// Cell (10 bits per axis), height band (1 m, 3 bits) and side (2 bits).
/// Returns false outside the range of the key.
bool signatureKey(int x, int y, int band, int side, uint32_t& key) {
    x += kSignatureOffset;
    y += kSignatureOffset;
    if (x < 0 || y < 0 || x >= 2 * kSignatureOffset || y >= 2 * kSignatureOffset) {
        return false;
    }
    band = std::min(std::max(band, 0), 7);
    key = (static_cast<uint32_t>(x) << 15) | (static_cast<uint32_t>(y) << 5) |
          (static_cast<uint32_t>(band) << 2) | static_cast<uint32_t>(side);
    return true;
}

/// Quadrant of a horizontal direction; 45 degree borders.
int sideOf(float nx, float ny) {
    if (std::fabs(nx) >= std::fabs(ny)) {
        return nx >= 0.0F ? 0 : 1;
    }
    return ny >= 0.0F ? 2 : 3;
}

}  // namespace

HelixLocalizer::HelixLocalizer(const HelixLocalizerConfig& config)
    : config_(config), graph_(config.graph) {}

void HelixLocalizer::buildSignature(Keyframe& k) const {
    const float min_horizontal =
        static_cast<float>(config_.registration.min_horizontal_normal);
    std::vector<std::size_t> vertical;
    for (std::size_t i = 0; i < k.surfels.size(); ++i) {
        if (std::hypot(k.surfels[i].normal.x(), k.surfels[i].normal.y()) >= min_horizontal) {
            vertical.push_back(i);
        }
    }
    // Every surface, dilated by one cell and by the neighbouring side: a
    // rotated view changes the quadrant of a normal near its border.
    const double inverse = 1.0 / config_.signature_cell;
    k.signature.clear();
    for (std::size_t i : vertical) {
        const HelixSurfel& s = k.surfels[i];
        const int x = static_cast<int>(std::floor(s.position.x() * inverse));
        const int y = static_cast<int>(std::floor(s.position.y() * inverse));
        const int band = static_cast<int>(std::floor(s.position.z()));
        const int side = sideOf(s.normal.x(), s.normal.y());
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                uint32_t key = 0;
                if (signatureKey(x + dx, y + dy, band, side, key)) {
                    k.signature.push_back(key);
                }
            }
        }
    }
    std::sort(k.signature.begin(), k.signature.end());
    k.signature.erase(std::unique(k.signature.begin(), k.signature.end()), k.signature.end());
    // Samples spread over the keyframe.
    k.samples.clear();
    const std::size_t wanted = static_cast<std::size_t>(std::max(config_.signature_samples, 1));
    if (vertical.size() <= wanted) {
        k.samples = vertical;
    } else {
        const double stride = static_cast<double>(vertical.size()) / static_cast<double>(wanted);
        for (std::size_t i = 0; i < wanted; ++i) {
            k.samples.push_back(vertical[static_cast<std::size_t>(static_cast<double>(i) * stride)]);
        }
    }
}

double HelixLocalizer::overlap(int query, int reference) const {
    const Keyframe& q = keyframes_[static_cast<std::size_t>(query)];
    const Keyframe& r = keyframes_[static_cast<std::size_t>(reference)];
    if (q.samples.empty() || r.signature.empty()) {
        return 0.0;
    }
    const HelixPlanarPose t = graph_.pose(reference).between(graph_.pose(query));
    const float c = static_cast<float>(std::cos(t.yaw));
    const float s = static_cast<float>(std::sin(t.yaw));
    const float inverse = static_cast<float>(1.0 / config_.signature_cell);
    int found = 0;
    for (std::size_t i : q.samples) {
        const HelixSurfel& surfel = q.surfels[i];
        const Eigen::Vector3f& p = surfel.position;
        const Eigen::Vector3f& n = surfel.normal;
        const float x = c * p.x() - s * p.y() + static_cast<float>(t.x);
        const float y = s * p.x() + c * p.y() + static_cast<float>(t.y);
        uint32_t key = 0;
        if (signatureKey(static_cast<int>(std::floor(x * inverse)),
                         static_cast<int>(std::floor(y * inverse)),
                         static_cast<int>(std::floor(p.z())),
                         sideOf(c * n.x() - s * n.y(), s * n.x() + c * n.y()), key) &&
            std::binary_search(r.signature.begin(), r.signature.end(), key)) {
            ++found;
        }
    }
    return static_cast<double>(found) / static_cast<double>(q.samples.size());
}

void HelixLocalizer::buildSubmap(int center, int low, int high, HelixSurfelIndex& index,
                                 HelixFreeSpace& space, std::vector<int>& members) const {
    const double at = keyframes_[static_cast<std::size_t>(center)].path;
    low = std::max(low, center - config_.submap_keyframes);
    high = std::min(high, center + config_.submap_keyframes);
    HelixSurfelList all;
    HelixSurfelList moved;
    for (int i = low; i <= high; ++i) {
        const Keyframe& k = keyframes_[static_cast<std::size_t>(i)];
        if (std::fabs(k.path - at) > config_.submap_path) {
            continue;
        }
        const HelixPlanarPose pose = graph_.pose(center).between(graph_.pose(i));
        helixTransformSurfels(k.surfels, pose, moved);
        for (HelixSurfel& s : moved) {
            s.view = static_cast<int32_t>(members.size());
        }
        members.push_back(i);
        all.insert(all.end(), moved.begin(), moved.end());
        space.target.push_back({pose, &k.free});
    }
    index.build(all, config_.index_cell);
}

bool HelixLocalizer::tryFactor(int from, int to, int low, int high, bool loop, double overlap) {
    Eigen::Matrix3d prior;
    if (!graph_.relativeCovariance(from, to, prior)) {
        return false;
    }
    if (std::sqrt(std::max(prior(0, 0), prior(1, 1))) > config_.max_prior_xy ||
        std::sqrt(prior(2, 2)) > config_.max_prior_yaw) {
        return false;
    }
    loop ? ++stats_.loops_tried : ++stats_.sequential_tried;
    HelixSurfelIndex index;
    HelixFreeSpace space;
    std::vector<int> members;
    buildSubmap(from, low, high, index, space, members);
    space.source = &keyframes_[static_cast<std::size_t>(to)].free;
    const HelixPlanarPose predicted = graph_.pose(from).between(graph_.pose(to));
    const HelixRegistration r = helixRegister(keyframes_[static_cast<std::size_t>(to)].surfels, index, predicted,
                                              prior, config_.registration, loop ? &space : nullptr);
    if (!r.accepted) {
        stats_.rejected_registration += loop ? 1 : 0;
        return false;
    }
    // A loop also inherits the errors of the poses inside the submap. It
    // averages over the views, and however these are correlated, their mean
    // has at most the mean of their covariances. The matches in sequence look
    // at the same views again and again, so there these errors cancel.
    Eigen::Matrix3d information = r.information;
    if (loop && config_.submap_error) {
        Eigen::Matrix3d inside = Eigen::Matrix3d::Zero();
        for (std::size_t i = 0; i < r.views.size(); ++i) {
            Eigen::Matrix3d c;
            if (r.views[i].pairs > 0 && graph_.relativeCovariance(from, members[i], c)) {
                inside += static_cast<double>(r.views[i].pairs) / r.inliers * c;
            }
        }
        information = helixAddCovariance(information, inside);
    }
    // Is the correction plausible? S = prior + R, only along the directions
    // the registration measured: e^T (prior + R)^-1 e with R = Lambda^-1 is
    // e^T Lambda (Lambda + Lambda prior Lambda)^+ Lambda e; the information
    // form below stays valid for a singular Lambda.
    const Eigen::Vector3d e(r.measurement.x - predicted.x, r.measurement.y - predicted.y,
                            helixWrapAngle(r.measurement.yaw - predicted.yaw));
    const double chi2 = e.dot(helixAddCovariance(information, prior) * e);
    if (!std::isfinite(chi2) || chi2 > config_.gate_chi2) {
        stats_.rejected_gate += loop ? 1 : 0;
        return false;
    }
    const std::size_t before = graph_.factors().size();
    const auto add = [&](int at, const HelixPlanarPose& measurement, const Eigen::Matrix3d& known) {
        HelixPoseFactor f;
        f.from = at;
        f.to = to;
        f.measurement = measurement;
        f.information = known;
        f.robust = loop;
        graph_.addFactor(f);
    };
    if (config_.per_view) {
        int most = 0;
        for (const HelixRegistration::View& v : r.views) {
            most = std::max(most, v.pairs);
        }
        for (std::size_t i = 0; i < r.views.size(); ++i) {
            // A view with next to no pairs says nothing.
            const HelixRegistration::View& v = r.views[i];
            if (v.pairs < std::min(25, most)) {
                continue;
            }
            const HelixPlanarPose at = graph_.pose(from).between(graph_.pose(members[i]));
            Eigen::Matrix3d turn = Eigen::Matrix3d::Identity();
            turn.topLeftCorner<2, 2>() = Eigen::Rotation2Dd(at.yaw).toRotationMatrix();
            const Eigen::Matrix3d known = turn.transpose() * v.information * turn;
            add(members[i], at.between(v.measurement), 0.5 * (known + known.transpose()));
        }
    } else {
        add(from, r.measurement, information);
    }
    if (loop) {
        ++stats_.loops_added;
        HelixLoopRecord record;
        record.from = from;
        record.to = to;
        record.overlap = overlap;
        record.prior_xy = std::sqrt(std::max(prior(0, 0), prior(1, 1)));
        record.first_factor = before;
        record.factors = graph_.factors().size() - before;
        record.registration = r;
        record.registration.information = information;
        loops_.push_back(record);
    } else {
        ++stats_.sequential_added;
    }
    return true;
}

int HelixLocalizer::addKeyframe(const HelixPlanarPose& odometry,
                                const Eigen::Matrix3d& odometry_covariance, double path_length,
                                const HelixSurfelList& surfels, const HelixPlanarPose& origin,
                                double sensor_height) {
    const int index = graph_.addPose(size() == 0 ? origin : graph_.pose(size() - 1).compose(odometry));
    keyframes_.emplace_back();
    Keyframe& k = keyframes_.back();
    k.path = path_length;
    k.surfels = surfels;
    k.free.build(surfels, Eigen::Vector3f(0.0F, 0.0F, static_cast<float>(sensor_height)));
    buildSignature(k);
    ++stats_.keyframes;
    if (index == 0) {
        return index;
    }

    HelixPoseFactor f;
    f.from = index - 1;
    f.to = index;
    f.measurement = odometry;
    Eigen::Matrix3d covariance = odometry_covariance;
    const double fxy = config_.odometry_floor_xy * config_.odometry_floor_xy;
    covariance.diagonal() += Eigen::Vector3d(fxy, fxy, config_.odometry_floor_yaw *
                                                           config_.odometry_floor_yaw);
    f.information = covariance.inverse();
    graph_.addFactor(f);

    bool changed = false;
    if (config_.sequential && overlap(index, index - 1) >= config_.min_overlap) {
        changed = tryFactor(index - 1, index, 0, index - 1, false, 0.0);
    }
    if (changed) {
        // The new pose moves; the loop search below uses the better one.
        graph_.optimize();
        ++stats_.optimizations;
    }

    if (config_.loops) {
        struct Candidate {
            int index;
            double overlap;
        };
        std::vector<Candidate> candidates;
        const HelixPlanarPose& here = graph_.pose(index);
        for (int j = 0; j < index; ++j) {
            if (path_length - keyframes_[static_cast<std::size_t>(j)].path < config_.loop_min_path) {
                break;  // paths only grow
            }
            if (graph_.pose(j).distanceTo(here) > 10.0) {
                continue;
            }
            const double o = overlap(index, j);
            if (o >= config_.min_overlap) {
                candidates.push_back({j, o});
            }
        }
        std::stable_sort(candidates.begin(), candidates.end(),
                         [](const Candidate& a, const Candidate& b) { return a.overlap > b.overlap; });
        bool added = false;
        std::vector<int> used;
        int tried = 0;
        for (const Candidate& c : candidates) {
            if (static_cast<int>(used.size()) >= config_.max_loops_per_keyframe ||
                tried >= 2 * config_.max_loops_per_keyframe) {
                break;
            }
            // Different passes only: a second loop must be another visit.
            bool near = false;
            for (int u : used) {
                near = near || std::fabs(keyframes_[static_cast<std::size_t>(u)].path -
                                         keyframes_[static_cast<std::size_t>(c.index)].path) <
                                   config_.loop_min_path;
            }
            if (near) {
                continue;
            }
            ++tried;
            int high = index - 1;
            while (high > c.index && path_length - keyframes_[static_cast<std::size_t>(high)].path <
                                         0.5 * config_.loop_min_path) {
                --high;  // the submap must not contain the present
            }
            if (tryFactor(c.index, index, 0, high, true, c.overlap)) {
                used.push_back(c.index);
                added = true;
            }
        }
        if (added) {
            graph_.optimize();
            ++stats_.optimizations;
        }
    }
    return index;
}

}  // namespace hesfm
