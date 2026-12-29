/**
 * @file helix_pose_graph.cpp
 * @brief Planar pose graph (x, y, yaw) with joint covariances.
 * @author Anonymous Authors
 * @date 2026
 */

#include "hesfm/helix_pose_graph.h"

#include <Eigen/Dense>

#include <algorithm>
#include <stdexcept>

namespace hesfm {

namespace {

constexpr double kPi = 3.14159265358979323846;

}  // namespace

double helixWrapAngle(double angle) {
    double a = std::remainder(angle, 2.0 * kPi);
    if (a <= -kPi) {
        a += 2.0 * kPi;
    }
    return a;
}

HelixPlanarPose HelixPlanarPose::compose(const HelixPlanarPose& other) const {
    const double c = std::cos(yaw);
    const double s = std::sin(yaw);
    return HelixPlanarPose(x + c * other.x - s * other.y, y + s * other.x + c * other.y,
                           helixWrapAngle(yaw + other.yaw));
}

HelixPlanarPose HelixPlanarPose::inverse() const {
    const double c = std::cos(yaw);
    const double s = std::sin(yaw);
    return HelixPlanarPose(-(c * x + s * y), -(-s * x + c * y), helixWrapAngle(-yaw));
}

HelixPlanarPose HelixPlanarPose::between(const HelixPlanarPose& other) const {
    const double c = std::cos(yaw);
    const double s = std::sin(yaw);
    const double dx = other.x - x;
    const double dy = other.y - y;
    return HelixPlanarPose(c * dx + s * dy, -s * dx + c * dy, helixWrapAngle(other.yaw - yaw));
}

Eigen::Vector3d HelixPlanarPose::apply(const Eigen::Vector3d& p) const {
    const double c = std::cos(yaw);
    const double s = std::sin(yaw);
    return Eigen::Vector3d(x + c * p.x() - s * p.y(), y + s * p.x() + c * p.y(), p.z());
}

Eigen::Vector3d helixFactorError(const HelixPlanarPose& from, const HelixPlanarPose& to,
                                 const HelixPlanarPose& z, Eigen::Matrix3d* jacobian_from,
                                 Eigen::Matrix3d* jacobian_to) {
    const double c = std::cos(from.yaw);
    const double s = std::sin(from.yaw);
    const double dx = to.x - from.x;
    const double dy = to.y - from.y;
    if (jacobian_from != nullptr) {
        *jacobian_from << -c, -s, -s * dx + c * dy,
                           s, -c, -c * dx - s * dy,
                          0.0, 0.0, -1.0;
    }
    if (jacobian_to != nullptr) {
        *jacobian_to << c, s, 0.0,
                       -s, c, 0.0,
                       0.0, 0.0, 1.0;
    }
    return Eigen::Vector3d(c * dx + s * dy - z.x, -s * dx + c * dy - z.y,
                           helixWrapAngle(to.yaw - from.yaw - z.yaw));
}

HelixPoseGraph::HelixPoseGraph(const HelixPoseGraphConfig& config) : config_(config) {}

int HelixPoseGraph::addPose(const HelixPlanarPose& initial) {
    poses_.push_back(initial);
    ordered_ = factorized_ = false;
    return size() - 1;
}

void HelixPoseGraph::addFactor(const HelixPoseFactor& factor) {
    if (factor.from < 0 || factor.to < 0 || factor.from >= size() || factor.to >= size() ||
        factor.from == factor.to) {
        throw std::invalid_argument("HelixPoseGraph::addFactor: bad pose index");
    }
    factors_.push_back(factor);
    ordered_ = factorized_ = false;
}

double HelixPoseGraph::robustWeight(const HelixPoseFactor& factor, double chi2) const {
    if (!factor.robust || !(config_.robust_chi2 > 0.0)) {
        return 1.0;
    }
    return 1.0 / (1.0 + chi2 / config_.robust_chi2);
}

double HelixPoseGraph::chi2(const HelixPoseFactor& factor) const {
    const Eigen::Vector3d e =
        helixFactorError(pose(factor.from), pose(factor.to), factor.measurement);
    return e.dot(factor.information * e);
}

double HelixPoseGraph::costAt(const std::vector<HelixPlanarPose>& poses) const {
    double total = 0.0;
    for (const HelixPoseFactor& f : factors_) {
        const Eigen::Vector3d e = helixFactorError(poses[static_cast<std::size_t>(f.from)],
                                                   poses[static_cast<std::size_t>(f.to)],
                                                   f.measurement);
        const double c2 = e.dot(f.information * e);
        // Cauchy: c^2 log(1 + chi2 / c^2), whose weight is robustWeight().
        total += f.robust && config_.robust_chi2 > 0.0
                     ? config_.robust_chi2 * std::log1p(c2 / config_.robust_chi2)
                     : c2;
    }
    return total;
}

double HelixPoseGraph::cost() const { return costAt(poses_); }

void HelixPoseGraph::linearize(const std::vector<HelixPlanarPose>& poses, Sparse& hessian,
                               Eigen::VectorXd* gradient) const {
    const int unknowns = 3 * (size() - 1);
    std::vector<Eigen::Triplet<double>> entries;
    entries.reserve(factors_.size() * 36);
    if (gradient != nullptr) {
        gradient->setZero(unknowns);
    }
    // The lower triangle is enough for the factorisation.
    auto addBlock = [&](int a, int b, const Eigen::Matrix3d& block) {
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                const int row = 3 * (a - 1) + r;
                const int col = 3 * (b - 1) + c;
                if (row >= col) {
                    entries.emplace_back(row, col, block(r, c));
                }
            }
        }
    };
    for (const HelixPoseFactor& f : factors_) {
        Eigen::Matrix3d ji, jj;
        const Eigen::Vector3d e = helixFactorError(poses[static_cast<std::size_t>(f.from)],
                                                   poses[static_cast<std::size_t>(f.to)],
                                                   f.measurement, &ji, &jj);
        const Eigen::Matrix3d info =
            f.information * robustWeight(f, e.dot(f.information * e));
        const Eigen::Matrix3d ii = ji.transpose() * info * ji;
        const Eigen::Matrix3d ij = ji.transpose() * info * jj;
        const Eigen::Matrix3d jjb = jj.transpose() * info * jj;
        if (f.from > 0) {
            addBlock(f.from, f.from, ii);
        }
        if (f.to > 0) {
            addBlock(f.to, f.to, jjb);
        }
        if (f.from > 0 && f.to > 0) {
            if (f.from > f.to) {
                addBlock(f.from, f.to, ij);
            } else {
                addBlock(f.to, f.from, ij.transpose());
            }
        }
        if (gradient != nullptr) {
            if (f.from > 0) {
                gradient->segment<3>(3 * (f.from - 1)) += ji.transpose() * info * e;
            }
            if (f.to > 0) {
                gradient->segment<3>(3 * (f.to - 1)) += jj.transpose() * info * e;
            }
        }
    }
    hessian.resize(unknowns, unknowns);
    hessian.setFromTriplets(entries.begin(), entries.end());
}

bool HelixPoseGraph::factorize(const Sparse& hessian) const {
    if (!ordered_) {
        solver_ = std::make_unique<Solver>();
        solver_->analyzePattern(hessian);
        ordered_ = true;
    }
    solver_->factorize(hessian);
    return solver_->info() == Eigen::Success && solver_->vectorD().minCoeff() > 0.0;
}

int HelixPoseGraph::optimize() {
    if (size() < 2) {
        return 0;
    }
    factorized_ = false;
    std::vector<HelixPlanarPose> current = poses_;
    double current_cost = costAt(current);
    Sparse hessian;
    Eigen::VectorXd gradient;
    int iteration = 0;
    for (; iteration < config_.max_iterations; ++iteration) {
        linearize(current, hessian, &gradient);
        if (!factorize(hessian)) {
            return -1;
        }
        const Eigen::VectorXd step = solver_->solve(-gradient);
        if (!step.allFinite()) {
            return -1;
        }
        double scale = 1.0;
        bool improved = false;
        std::vector<HelixPlanarPose> next = current;
        for (int half = 0; half < 6; ++half, scale *= 0.5) {
            for (int i = 1; i < size(); ++i) {
                const std::size_t k = static_cast<std::size_t>(i);
                next[k].x = current[k].x + scale * step(3 * (i - 1));
                next[k].y = current[k].y + scale * step(3 * (i - 1) + 1);
                next[k].yaw = helixWrapAngle(current[k].yaw + scale * step(3 * (i - 1) + 2));
            }
            const double next_cost = costAt(next);
            if (next_cost <= current_cost * (1.0 + 1e-12) + 1e-12) {
                improved = true;
                current_cost = next_cost;
                break;
            }
        }
        if (!improved) {
            break;
        }
        current.swap(next);
        if (scale * step.cwiseAbs().maxCoeff() < config_.tolerance) {
            ++iteration;
            break;
        }
    }
    poses_ = current;
    return iteration;
}

const HelixPoseGraph::Solver* HelixPoseGraph::solver() const {
    if (!factorized_) {
        solver_ok_ = false;
        if (size() >= 2) {
            Sparse hessian;
            linearize(poses_, hessian, nullptr);
            solver_ok_ = factorize(hessian);
        }
        factorized_ = true;
    }
    return solver_ok_ ? solver_.get() : nullptr;
}

bool HelixPoseGraph::covariance(Eigen::MatrixXd& out) const {
    const int n = size();
    out.setZero(3 * n, 3 * n);
    if (n < 2) {
        return n == 1;
    }
    const Solver* s = solver();
    if (s == nullptr) {
        return false;
    }
    const int unknowns = 3 * (n - 1);
    const Eigen::MatrixXd inverse = s->solve(Eigen::MatrixXd::Identity(unknowns, unknowns));
    out.bottomRightCorner(unknowns, unknowns) = 0.5 * (inverse + inverse.transpose());
    return out.allFinite();
}

bool HelixPoseGraph::columns(int index, Eigen::MatrixXd& out) const {
    const Solver* s = solver();
    if (s == nullptr) {
        return false;
    }
    Eigen::MatrixXd rhs = Eigen::MatrixXd::Zero(3 * (size() - 1), 3);
    if (index > 0) {
        rhs.block<3, 3>(3 * (index - 1), 0).setIdentity();
    }
    out = s->solve(rhs);
    return out.allFinite();
}

bool HelixPoseGraph::marginal(int index, Eigen::Matrix3d& out) const {
    out.setZero();
    if (index == 0) {
        return true;
    }
    Eigen::MatrixXd c;
    if (!columns(index, c)) {
        return false;
    }
    out = c.block<3, 3>(3 * (index - 1), 0);
    out = 0.5 * (out + out.transpose()).eval();
    return true;
}

bool HelixPoseGraph::relativeCovariance(int from, int to, Eigen::Matrix3d& out) const {
    out.setZero();
    if (from == to) {
        return true;
    }
    Eigen::MatrixXd cf, ct;
    if (!columns(from, cf) || !columns(to, ct)) {
        return false;
    }
    Eigen::Matrix3d ff = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d ft = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d tt = Eigen::Matrix3d::Zero();
    if (from > 0) {
        ff = cf.block<3, 3>(3 * (from - 1), 0);
        ft = ct.block<3, 3>(3 * (from - 1), 0);
    }
    if (to > 0) {
        tt = ct.block<3, 3>(3 * (to - 1), 0);
    }
    Eigen::Matrix3d ji, jj;
    helixFactorError(pose(from), pose(to), HelixPlanarPose(), &ji, &jj);
    out = ji * ff * ji.transpose() + ji * ft * jj.transpose() +
          jj * ft.transpose() * ji.transpose() + jj * tt * jj.transpose();
    out = 0.5 * (out + out.transpose()).eval();
    return out.allFinite();
}

Eigen::Matrix3d helixAddCovariance(const Eigen::Matrix3d& information, const Eigen::Matrix3d& covariance) {
    const Eigen::Matrix3d inner = Eigen::Matrix3d::Identity() + information * covariance;
    const Eigen::Matrix3d out =
        information - information * covariance * inner.partialPivLu().solve(information);
    return 0.5 * (out + out.transpose());
}

}  // namespace hesfm
