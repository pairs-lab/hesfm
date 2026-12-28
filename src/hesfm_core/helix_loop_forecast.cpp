/**
 * @file helix_loop_forecast.cpp
 * @brief What do these loop closures bring back? Asked thousands of times per decision.
 * @author Anonymous Authors
 * @date 2026
 */

#include "hesfm/helix_loop_forecast.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>

namespace hesfm {

namespace {

constexpr int kBlock = 64;  ///< keyframes at a time, so that their numbers stay in the cache

/// Displacement of the pose `to` by an error of the pose `from`.
Eigen::Matrix3d leverOf(const HelixPlanarPose& from, const HelixPlanarPose& to) {
    Eigen::Matrix3d j = Eigen::Matrix3d::Identity();
    j(0, 2) = -(to.y - from.y);
    j(1, 2) = to.x - from.x;
    return j;
}

/// G with G G^T = m, for a positive semidefinite m.
Eigen::Matrix3d rootOf(const Eigen::Matrix3d& m) {
    Eigen::Matrix3d g = Eigen::Matrix3d::Zero();
    for (int c = 0; c < 3; ++c) {
        const double left = m(c, c) - g.row(c).head(c).squaredNorm();
        if (left <= 1e-12 * m(c, c)) {
            continue;  // the axes before this one say it all
        }
        g(c, c) = std::sqrt(left);
        for (int r = c + 1; r < 3; ++r) {
            g(r, c) = (0.5 * (m(r, c) + m(c, r)) - g.row(r).head(c).dot(g.row(c).head(c))) / g(c, c);
        }
    }
    return g;
}

}  // namespace

void HelixLoopForecast::set(const HelixAccuracyModel& model, const std::vector<double>& weights,
                            const std::vector<Eigen::Vector2d>& centres, const HelixToleranceTable& table,
                            bool poses) {
    model_ = &model;
    table_ = &table;
    poses_ = poses;
    std::vector<int> with;
    for (int k = 0; k < model.size(); ++k) {
        if (weights[static_cast<std::size_t>(k)] > 1e-9) {
            with.push_back(k);
        }
    }
    const long rows = static_cast<long>(with.size());
    const long columns = 3L * model.size();
    Eigen::ArrayXd ax(rows), ay(rows);
    weight_.resize(rows);
    for (long r = 0; r < rows; ++r) {
        const int k = with[static_cast<std::size_t>(r)];
        const Eigen::Vector2d& c = centres[static_cast<std::size_t>(k)];
        ax(r) = -(c.y() - model.pose(k).y);
        ay(r) = c.x() - model.pose(k).x;
        weight_(r) = weights[static_cast<std::size_t>(k)];
    }
    const Eigen::MatrixXd& s = model.covariance();
    x_.resize(rows, columns);
    y_.resize(rows, columns);
#pragma omp parallel for schedule(static)
    for (long c = 0; c < columns; ++c) {
        const double* of = s.data() + c * s.rows();
        for (long r = 0; r < rows; ++r) {
            const double* e = of + 3L * with[static_cast<std::size_t>(r)];
            x_(r, c) = e[0] + ax(r) * e[2];
            y_(r, c) = e[1] + ay(r) * e[2];
        }
    }
    xx_.resize(rows);
    xy_.resize(rows);
    yy_.resize(rows);
    for (long r = 0; r < rows; ++r) {
        const long c = 3L * with[static_cast<std::size_t>(r)];
        xx_(r) = x_(r, c) + ax(r) * x_(r, c + 2);
        xy_(r) = x_(r, c + 1) + ay(r) * x_(r, c + 2);
        yy_(r) = y_(r, c + 1) + ay(r) * y_(r, c + 2);
    }
    Eigen::ArrayXd share(rows);
    table.within(xx_.data(), xy_.data(), yy_.data(), share.data(), static_cast<int>(rows));
    usable_ = (weight_ * share).sum();
    with_ = std::move(with);
    slope_.resize(0);
}

void HelixLoopForecast::owe(const std::vector<double>& slope, const std::vector<double>& zero, const std::vector<double>& recent) {
    const long rows = static_cast<long>(with_.size());
    slope_.resize(rows);
    zero_.resize(rows);
    recent_.resize(rows);
    for (long r = 0; r < rows; ++r) {
        const std::size_t k = static_cast<std::size_t>(with_[static_cast<std::size_t>(r)]);
        slope_(r) = slope[k];
        zero_(r) = zero[k];
        recent_(r) = recent[k];
    }
    Eigen::ArrayXd share(rows);
    table_->within(xx_.data(), xy_.data(), yy_.data(), share.data(), static_cast<int>(rows));
    recent_now_ = (recent_ * share).sum();
}

void HelixLoopForecast::begin(const std::vector<HelixPlanarPose>& frames, const std::vector<Eigen::Matrix3d>& odometry,
                              const std::vector<HelixPredictedLoop>& loops, const std::vector<double>& times,
                              Motion& motion) const {
    const Eigen::MatrixXd& s = model_->covariance();
    const int newest = model_->size() - 1;
    const HelixPlanarPose& start = model_->pose(newest);
    // ---- what the motion adds to the error until every frame ----
    std::vector<Eigen::Matrix3d> noise;
    Eigen::Matrix3d sum = Eigen::Matrix3d::Zero();
    for (std::size_t f = 0; f < frames.size(); ++f) {
        const HelixPlanarPose& at = f > 0 ? frames[f - 1] : start;
        const Eigen::Matrix3d step = leverOf(at, frames[f]);
        Eigen::Matrix3d turn = Eigen::Matrix3d::Identity();
        turn.topLeftCorner<2, 2>() = Eigen::Rotation2Dd(at.yaw).toRotationMatrix();
        sum = step * sum * step.transpose() + turn * odometry[f] * turn.transpose();
        noise.push_back(sum);
    }
    // ---- the keyframes that the loops are about ----
    motion.about.assign(1, newest);
    std::vector<long> place;
    for (const HelixPredictedLoop& l : loops) {
        const auto known = std::find(motion.about.begin() + 1, motion.about.end(), l.keyframe);
        place.push_back(known - motion.about.begin());
        if (known == motion.about.end()) {
            motion.about.push_back(l.keyframe);
        }
    }
    const long q = 3L * static_cast<long>(motion.about.size());
    Eigen::MatrixXd known(q, q);
    for (long a = 0; a < q; a += 3) {
        for (long b = 0; b < q; b += 3) {
            known.block<3, 3>(a, b) = s.block<3, 3>(3 * motion.about[static_cast<std::size_t>(a / 3)],
                                                    3 * motion.about[static_cast<std::size_t>(b / 3)]);
        }
    }
    // ---- the error of every loop ----
    const long count = static_cast<long>(loops.size());
    motion.coefficients.setZero(q, 3 * count);
    motion.root.clear();
    motion.times.clear();
    std::vector<Eigen::Matrix3d> jt;
    for (long l = 0; l < count; ++l) {
        const HelixPredictedLoop& loop = loops[static_cast<std::size_t>(l)];
        const HelixPlanarPose& from = model_->pose(loop.keyframe);
        const HelixPlanarPose& to = frames[static_cast<std::size_t>(loop.frame)];
        Eigen::Matrix3d ji, jf;
        helixFactorError(from, to, from.between(to), &ji, &jf);
        motion.coefficients.block<3, 3>(0, 3 * l) = leverOf(start, to).transpose() * jf.transpose();
        motion.coefficients.block<3, 3>(3 * place[static_cast<std::size_t>(l)], 3 * l) = ji.transpose();
        motion.root.push_back(rootOf(loop.information));
        motion.times.push_back(times[static_cast<std::size_t>(loop.frame)]);
        jt.push_back(jf);
    }
    const Eigen::MatrixXd of = known * motion.coefficients;
    motion.errors = motion.coefficients.transpose() * of;
    for (long l = 0; l < count; ++l) {
        const std::size_t later = static_cast<std::size_t>(loops[static_cast<std::size_t>(l)].frame);
        for (long k = 0; k <= l; ++k) {
            const std::size_t first = static_cast<std::size_t>(loops[static_cast<std::size_t>(k)].frame);
            const Eigen::Matrix3d both = jt[static_cast<std::size_t>(l)] * leverOf(frames[first], frames[later]) *
                                         noise[first] * jt[static_cast<std::size_t>(k)].transpose();
            motion.errors.block<3, 3>(3 * l, 3 * k) += both;
        }
    }
    // ---- the last frame ----
    const HelixPlanarPose& end = frames.empty() ? start : frames.back();
    const Eigen::Matrix3d there = leverOf(start, end);
    motion.head = there * known.topLeftCorner<3, 3>() * there.transpose() + sum;
    motion.head_loops = there * of.topRows<3>();
    for (long l = 0; l < count; ++l) {
        const std::size_t f = static_cast<std::size_t>(loops[static_cast<std::size_t>(l)].frame);
        motion.head_loops.middleCols<3>(3 * l) += leverOf(frames[f], end) * noise[f] * jt[static_cast<std::size_t>(l)].transpose();
    }
    if (poses_) {
        motion.columns.resize(s.rows(), q);
        for (long a = 0; a < q; a += 3) {
            motion.columns.middleCols<3>(a) = s.middleCols<3>(3 * motion.about[static_cast<std::size_t>(a / 3)]);
        }
    }
}

void HelixLoopForecast::close(const Motion& motion, const std::vector<int>& loops, bool when, Outcome& out) const {
    // ---- the loops, one after another ----
    // What loop a tells beyond the ones before it, scaled to unit variance, is
    // w_a. cross(a, b) = cov(z_a, w_b), and w_a changes a keyframe k by
    // S(k, Q) v_a.
    const long q = motion.coefficients.rows();
    std::vector<Eigen::Matrix3d> cross;  // row after row, a (a - 1) / 2 before row a
    std::vector<Eigen::Matrix3d> scale;
    Eigen::MatrixXd v(q, 3 * static_cast<long>(loops.size()));
    Eigen::MatrixXd h(3, v.cols());
    out.closed.clear();
    out.head = motion.head;
    for (const int l : loops) {
        const std::size_t a = out.closed.size();
        const std::size_t row = a * (a - (a > 0 ? 1 : 0)) / 2;
        cross.resize(row + a);
        Eigen::Matrix3d p = motion.errors.block<3, 3>(3 * l, 3 * l);
        for (std::size_t b = 0; b < a; ++b) {
            Eigen::Matrix3d c = motion.errors.block<3, 3>(3 * l, 3 * out.closed[b]);
            const std::size_t row_b = b * (b - (b > 0 ? 1 : 0)) / 2;
            for (std::size_t e = 0; e < b; ++e) {
                c.noalias() -= cross[row + e] * cross[row_b + e].transpose();
            }
            cross[row + b].noalias() = c * scale[b];
            p.noalias() -= cross[row + b] * cross[row + b].transpose();
        }
        if (!model_->passes(p)) {
            continue;
        }
        const Eigen::Matrix3d& g = motion.root[static_cast<std::size_t>(l)];
        const Eigen::LLT<Eigen::Matrix3d> inside(Eigen::Matrix3d::Identity() + g.transpose() * p * g);
        const Eigen::Matrix3d u = inside.matrixL().solve(g.transpose()).transpose();
        Eigen::Matrix<double, Eigen::Dynamic, 3> of = motion.coefficients.middleCols<3>(3 * l);
        Eigen::Matrix3d of_head = motion.head_loops.middleCols<3>(3 * l);
        for (std::size_t b = 0; b < a; ++b) {
            of.noalias() -= v.middleCols<3>(3 * static_cast<long>(b)) * cross[row + b].transpose();
            of_head.noalias() -= h.middleCols<3>(3 * static_cast<long>(b)) * cross[row + b].transpose();
        }
        v.middleCols<3>(3 * static_cast<long>(a)).noalias() = of * u;
        h.middleCols<3>(3 * static_cast<long>(a)).noalias() = of_head * u;
        const Eigen::Matrix3d of_a = h.middleCols<3>(3 * static_cast<long>(a));
        out.head.noalias() -= of_a * of_a.transpose();
        scale.push_back(u);
        out.closed.push_back(l);
    }
    const long count = static_cast<long>(out.closed.size());
    out.usable = usable_;
    out.when = out.owed = 0.0;
    const bool owe = slope_.size() > 0;
    out.recent = owe && count == 0 ? recent_now_ : 0.0;

    // ---- the surface of every keyframe ----
    std::vector<double> after(static_cast<std::size_t>(count), 0.0);
    const Eigen::MatrixXd all = when ? Eigen::MatrixXd() : Eigen::MatrixXd(v.leftCols(3 * count) * v.leftCols(3 * count).transpose());
    const long rows = weight_.size();
    for (long first = 0; first < rows && count > 0; first += kBlock) {
        const int n = static_cast<int>(std::min<long>(kBlock, rows - first));
        double xx[kBlock], xy[kBlock], yy[kBlock], share[kBlock];
        std::copy_n(xx_.data() + first, n, xx);
        std::copy_n(xy_.data() + first, n, xy);
        std::copy_n(yy_.data() + first, n, yy);
        const auto column = [&](const Eigen::MatrixXd& m, long c) {
            return m.data() + (3L * motion.about[static_cast<std::size_t>(c / 3)] + c % 3) * m.rows() + first;
        };
        const auto sum = [&] {
            table_->within(xx, xy, yy, share, n);
            const double* w = weight_.data() + first;
            double total = 0.0;
#pragma omp simd reduction(+ : total)
            for (int i = 0; i < n; ++i) {
                total += w[i] * share[i];
            }
            return total;
        };
        const auto pay = [&] {
            const double* s = slope_.data() + first;
            const double* z = zero_.data() + first;
            const double* r = recent_.data() + first;
            double owed = 0.0, recent = 0.0;
#pragma omp simd reduction(+ : owed, recent)
            for (int i = 0; i < n; ++i) {
                owed += std::max(s[i] * share[i] - z[i], 0.0);
                recent += r[i] * share[i];
            }
            out.owed += owed;
            out.recent += recent;
        };
        if (!when) {
            // All loops at once: x^T M x with the symmetric M = V V^T.
            for (long p = 0; p < q; ++p) {
                const double* xp = column(x_, p);
                const double* yp = column(y_, p);
                double tx[kBlock], ty[kBlock];
                const double half = 0.5 * all(p, p);
#pragma omp simd
                for (int i = 0; i < n; ++i) {
                    tx[i] = half * xp[i];
                    ty[i] = half * yp[i];
                }
                for (long r = 0; r < p; ++r) {
                    const double* xr = column(x_, r);
                    const double* yr = column(y_, r);
                    const double m = all(r, p);
#pragma omp simd
                    for (int i = 0; i < n; ++i) {
                        tx[i] += m * xr[i];
                        ty[i] += m * yr[i];
                    }
                }
#pragma omp simd
                for (int i = 0; i < n; ++i) {
                    xx[i] -= 2.0 * xp[i] * tx[i];
                    xy[i] -= xp[i] * ty[i] + yp[i] * tx[i];
                    yy[i] -= 2.0 * yp[i] * ty[i];
                }
            }
            after.back() += sum();
            if (owe) {
                pay();
            }
            continue;
        }
        for (long a = 0; a < count; ++a) {
            double x[3][kBlock] = {}, y[3][kBlock] = {};
            for (long c = 0; c < q; ++c) {
                const double* xc = column(x_, c);
                const double* yc = column(y_, c);
                const double m0 = v(c, 3 * a), m1 = v(c, 3 * a + 1), m2 = v(c, 3 * a + 2);
#pragma omp simd
                for (int i = 0; i < n; ++i) {
                    x[0][i] += m0 * xc[i];
                    x[1][i] += m1 * xc[i];
                    x[2][i] += m2 * xc[i];
                    y[0][i] += m0 * yc[i];
                    y[1][i] += m1 * yc[i];
                    y[2][i] += m2 * yc[i];
                }
            }
#pragma omp simd
            for (int i = 0; i < n; ++i) {
                xx[i] -= x[0][i] * x[0][i] + x[1][i] * x[1][i] + x[2][i] * x[2][i];
                xy[i] -= x[0][i] * y[0][i] + x[1][i] * y[1][i] + x[2][i] * y[2][i];
                yy[i] -= y[0][i] * y[0][i] + y[1][i] * y[1][i] + y[2][i] * y[2][i];
            }
            after[static_cast<std::size_t>(a)] += sum();
        }
        if (owe) {
            pay();
        }
    }
    if (count > 0) {
        out.usable = after.back();
    }
    if (when && count > 0) {
        double before = usable_, parts = 0.0;
        for (long a = 0; a < count; ++a) {
            const double part = std::max(after[static_cast<std::size_t>(a)] - before, 0.0) + 1e-9;
            parts += part;
            out.when += part * motion.times[static_cast<std::size_t>(out.closed[static_cast<std::size_t>(a)])];
            before = after[static_cast<std::size_t>(a)];
        }
        out.when /= parts;
    }

    // ---- the poses of all keyframes ----
    if (poses_) {
        const Eigen::MatrixXd change = motion.columns * v.leftCols(3 * count);
        out.trace = model_->covariance().trace() - change.squaredNorm();
        out.log_det = 0.0;
        for (int k = 0; k < model_->size(); ++k) {
            const auto of = change.middleRows<3>(3L * k);
            out.log_det += helixLogDeterminant(model_->marginal(k) - of * of.transpose()) / model_->size();
        }
    }
}

}  // namespace hesfm
