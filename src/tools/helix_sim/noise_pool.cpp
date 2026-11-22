/**
 * @file noise_pool.cpp
 * @brief M1p semantic input (see noise_pool.h).
 */
#include "helix_sim/noise_pool.h"

#include "helix_sim/bank.h"
#include "helix_sim/metrics.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>

namespace helix_sim {

namespace {

constexpr char kPoolMagic[4] = {'H', 'X', 'N', 'P'};
constexpr uint32_t kPoolVersion = 1;

bool fail(std::string* error, const std::string& text) {
    if (error != nullptr) {
        *error = text;
    }
    return false;
}

uint64_t mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

uint64_t asBits(int v) { return static_cast<uint64_t>(static_cast<int64_t>(v)); }

}  // namespace

bool NoisePool::load(const std::string& path, std::string* error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return fail(error, "cannot open the noise pool " + path);
    }
    const std::vector<uint8_t> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (raw.size() < 20 || std::memcmp(raw.data(), kPoolMagic, 4) != 0) {
        return fail(error, path + ": not a noise pool");
    }
    uint32_t head[4];
    std::memcpy(head, raw.data() + 4, sizeof(head));
    if (head[0] != kPoolVersion || head[1] == 0 || head[1] > 255 || head[2] == 0 || head[2] > 16 ||
        head[3] == 0 || head[3] >= head[1]) {
        return fail(error, path + ": unsupported pool header");
    }
    classes_ = static_cast<int>(head[1]);
    bins_n_ = static_cast<int>(head[2]);
    top_ = static_cast<int>(head[3]);
    bins_.assign(static_cast<std::size_t>(classes_ * bins_n_), Bin());
    std::size_t o = 20;
    for (Bin& b : bins_) {
        if (o + 4 > raw.size()) {
            return fail(error, path + ": truncated");
        }
        uint32_t n = 0;
        std::memcpy(&n, raw.data() + o, 4);
        o += 4;
        const std::size_t nt = static_cast<std::size_t>(n) * static_cast<std::size_t>(top_);
        const std::size_t need = nt + nt * 4 + static_cast<std::size_t>(n) * 4;
        if (o + need > raw.size()) {
            return fail(error, path + ": truncated");
        }
        b.cls.assign(raw.begin() + static_cast<std::ptrdiff_t>(o), raw.begin() + static_cast<std::ptrdiff_t>(o + nt));
        o += nt;
        b.alpha.resize(nt);
        std::memcpy(b.alpha.data(), raw.data() + o, nt * 4);
        o += nt * 4;
        b.resid.resize(n);
        std::memcpy(b.resid.data(), raw.data() + o, static_cast<std::size_t>(n) * 4);
        o += static_cast<std::size_t>(n) * 4;
        for (uint8_t c : b.cls) {
            if (c >= classes_) {
                return fail(error, path + ": a stored class is out of range");
            }
        }
    }
    if (o != raw.size()) {
        return fail(error, path + ": trailing bytes");
    }
    bytes_ = raw.size();
    sha256_ = sha256Hex(raw.data(), raw.size());
    return true;
}

std::size_t NoisePool::count(int c, int r) const {
    if (c < 0 || c >= classes_ || r < 0 || r >= bins_n_) {
        return 0;
    }
    return bins_[static_cast<std::size_t>(c * bins_n_ + r)].resid.size();
}

void NoisePool::fillAlpha(int c, int r, std::size_t k, float* alpha) const {
    const Bin& b = bins_[static_cast<std::size_t>(c * bins_n_ + r)];
    const float rest = b.resid[k] / static_cast<float>(classes_ - top_);
    std::fill(alpha, alpha + classes_, rest);
    for (int t = 0; t < top_; ++t) {
        const std::size_t i = k * static_cast<std::size_t>(top_) + static_cast<std::size_t>(t);
        alpha[b.cls[i]] = b.alpha[i];
    }
}

int NoisePool::rangeBin(double range_m) {
    if (!(range_m >= 1.0)) {
        return 0;
    }
    return range_m < 2.0 ? 1 : 2;
}

PoolModel::PoolModel(std::shared_ptr<const NoisePool> pool, uint64_t seed, const std::string& label)
    : pool_(std::move(pool)), seed_(mix(seed ^ 0x504F4F4CULL)), label_(label) {}

uint64_t PoolModel::groupHash(uint64_t seed, int instance, int cx, int cy, int cz, int sector, int range_bin,
                              int cls) {
    uint64_t h = mix(seed);
    for (int v : {instance, cx, cy, cz, sector, range_bin, cls}) {
        h = mix(h ^ asBits(v));
    }
    return h;
}

bool PoolModel::alpha(const RenderedFrame& frame, int pixel, float* alpha) {
    const std::size_t p = static_cast<std::size_t>(pixel);
    const uint8_t label = frame.label[p];
    if (label >= pool_->numClasses()) {
        ++ignore_;
        return false;
    }
    ++points_;
    const int c = label;
    const int r = NoisePool::rangeBin(static_cast<double>(frame.range_true[p]));
    int bin = r;
    if (pool_->count(c, bin) == 0) {
        bin = -1;
        for (int d = 1; d < pool_->numBins() && bin < 0; ++d) {
            for (int s : {r - d, r + d}) {
                if (bin < 0 && pool_->count(c, s) > 0) {
                    bin = s;
                }
            }
        }
        if (bin < 0) {
            ++misses_;
            std::fill(alpha, alpha + pool_->numClasses(), 1.0f);
            return true;
        }
        ++other_bin_;
    }
    const Eigen::Vector3f& q = frame.point_true[p];
    const Eigen::Vector3f& d = frame.direction[p];
    const double az = std::atan2(static_cast<double>(d.y()), static_cast<double>(d.x()));
    const int sector = std::min(7, static_cast<int>(std::floor((az + M_PI) / (2.0 * M_PI / 8.0))));
    const uint64_t h = groupHash(seed_, frame.instance[p], static_cast<int>(std::floor(q.x())),
                                 static_cast<int>(std::floor(q.y())), static_cast<int>(std::floor(q.z())),
                                 sector, r, c);
    const std::size_t k = static_cast<std::size_t>(h % pool_->count(c, bin));
    pool_->fillAlpha(c, bin, k, alpha);
    top1_correct_ += (std::max_element(alpha, alpha + pool_->numClasses()) - alpha) == c ? 1 : 0;
    return true;
}

std::string PoolModel::describeJson() const {
    std::ostringstream o;
    o << "{\"model\": \"pool\", \"is_oracle\": false, \"stage\": \"M1p\""
      << ", \"pool_file\": " << jsonString(label_) << ", \"pool_sha256\": " << jsonString(pool_->sha256())
      << ", \"pool_bytes\": " << pool_->fileBytes() << ", \"pool_json\": " << jsonString(json_check)
      << ", \"group\": \"instance, 1 m cell, 8 azimuth sectors, range bin\""
      << ", \"points\": " << points_ << ", \"ignore_pixels\": " << ignore_ << ", \"misses\": " << misses_
      << ", \"other_bin\": " << other_bin_ << ", \"top1_correct\": " << top1_correct_ << "}";
    return o.str();
}

}  // namespace helix_sim
