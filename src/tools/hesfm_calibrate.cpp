/**
 * @file hesfm_calibrate.cpp
 * @brief Finds the camera to LiDAR calibration of a recorded sequence without labels
 * @author Anonymous Authors
 * @date 2026
 *
 * The two input files come from scripts/benchmark/calibration_inputs.py. No ROS master is needed.
 *
 *   geometry  little endian
 *       int64    N points, F frames, K classes, rows, cols, image width, image height, 0
 *       float64  fx fy cx cy k1 k2 p1 p2
 *       float64  camera_from_lidar[4][4]
 *       float32  lidar[N][3]      points in the LiDAR frame at the time of the image
 *       float32  map[N][3]        the same points in the map frame
 *       int32    frame[N]         sorted
 *   beliefs   .npy, float16, [F][K][rows][cols]
 */

#include "hesfm/self_calibration.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Correction = hesfm::SelfCalibration::Correction;

const char* const kUsage =
    "Usage: hesfm_calibrate <geometry.bin> <beliefs.npy> [options]\n"
    "  --set key=value        cell, min_range, max_range, hidden_angle, points_per_frame, max_rotation, max_shift,\n"
    "                         rotation_step, shift_step, shift_scale, check_angle, min_gain, min_rise, seed\n"
    "  --seeds n              repeat the search with n random choices of points (default 1)\n"
    "  --frames a:b[:step]    use only these frames\n"
    "  --start r,r,r,s,s,s    start of the search, rotation vector in deg and shift in m\n"
    "  --error r,r,r,s,s,s    put a known error on the given calibration first\n"
    "  --shift-images n       pair every scan with the image n frames later, a control that must be rejected\n"
    "  --json file            write the result of the first search\n";

Correction parseCorrection(const std::string& text) {
    Correction c = Correction::Zero();
    std::stringstream in(text);
    std::string part;
    for (int k = 0; k < 6 && std::getline(in, part, ','); ++k) c[k] = std::stod(part);
    return c;
}

template <typename T>
std::vector<T> readArray(std::ifstream& in, size_t n) {
    std::vector<T> v(n);
    if (!in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(T))))
        throw std::runtime_error("the geometry file is too short");
    return v;
}

/// Shape and data position of a float16 array in C order.
std::vector<size_t> readNpyHeader(std::ifstream& in) {
    char magic[8];
    if (!in.read(magic, 8) || std::memcmp(magic, "\x93NUMPY", 6) != 0) throw std::runtime_error("the beliefs are not an .npy file");
    uint32_t length = 0;
    in.read(reinterpret_cast<char*>(&length), magic[6] == 1 ? 2 : 4);
    std::string header(length, ' ');
    in.read(&header[0], length);
    if (header.find("<f2") == std::string::npos || header.find("'fortran_order': False") == std::string::npos)
        throw std::runtime_error("the beliefs must be float16 in C order");
    const size_t open = header.find('('), close = header.find(')', open);
    std::vector<size_t> shape;
    std::stringstream numbers(header.substr(open + 1, close - open - 1));
    for (std::string part; std::getline(numbers, part, ',');)
        if (part.find_first_of("0123456789") != std::string::npos) shape.push_back(std::stoul(part));
    return shape;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << kUsage;
        return 2;
    }
    try {
        hesfm::SelfCalibrationConfig config;
        const std::map<std::string, std::function<void(double)>> keys = {
            {"cell", [&](double v) { config.cell = v; }},
            {"min_range", [&](double v) { config.min_range = v; }},
            {"max_range", [&](double v) { config.max_range = v; }},
            {"hidden_angle", [&](double v) { config.hidden_angle = v; }},
            {"points_per_frame", [&](double v) { config.points_per_frame = static_cast<int>(v); }},
            {"max_rotation", [&](double v) { config.max_rotation = v; }},
            {"max_shift", [&](double v) { config.max_shift = v; }},
            {"rotation_step", [&](double v) { config.rotation_step = v; }},
            {"shift_step", [&](double v) { config.shift_step = v; }},
            {"shift_scale", [&](double v) { config.shift_scale = v; }},
            {"check_angle", [&](double v) { config.check_angle = v; }},
            {"min_gain", [&](double v) { config.min_gain = v; }},
            {"min_rise", [&](double v) { config.min_rise = v; }},
            {"seed", [&](double v) { config.seed = static_cast<uint64_t>(v); }}};
        Correction start = Correction::Zero(), error = Correction::Zero();
        int seeds = 1, first = 0, last = 1 << 30, step = 1, shift = 0;
        std::string json;
        for (int i = 3; i < argc; ++i) {
            const std::string option = argv[i];
            if (++i >= argc) throw std::invalid_argument(option + " needs a value");
            const std::string value = argv[i];
            if (option == "--set") {
                const size_t eq = value.find('=');
                const auto key = keys.find(value.substr(0, eq));
                if (key == keys.end() || eq == std::string::npos) throw std::invalid_argument("unknown setting " + value);
                key->second(std::stod(value.substr(eq + 1)));
            }
            else if (option == "--seeds") seeds = std::stoi(value);
            else if (option == "--frames") {
                if (std::sscanf(value.c_str(), "%d:%d:%d", &first, &last, &step) < 2 || first < 0 || step < 1)
                    throw std::invalid_argument("--frames needs a:b or a:b:step");
            }
            else if (option == "--start") start = parseCorrection(value);
            else if (option == "--error") error = parseCorrection(value);
            else if (option == "--shift-images") shift = std::stoi(value);
            else if (option == "--json") json = value;
            else throw std::invalid_argument("unknown option " + option);
        }

        std::ifstream geometry(argv[1], std::ios::binary);
        if (!geometry) throw std::runtime_error(std::string("cannot open ") + argv[1]);
        const auto n = readArray<int64_t>(geometry, 8);
        const auto lens = readArray<double>(geometry, 8);
        const auto T = readArray<double>(geometry, 16);
        const auto lidar = readArray<float>(geometry, 3 * n[0]);
        const auto map = readArray<float>(geometry, 3 * n[0]);
        const auto frame = readArray<int32_t>(geometry, n[0]);
        hesfm::CameraModel camera;
        camera.fx = lens[0]; camera.fy = lens[1]; camera.cx = lens[2]; camera.cy = lens[3];
        camera.lens = {{lens[4], lens[5], lens[6], lens[7], 0.0}};
        camera.width = static_cast<int>(n[5]);
        camera.height = static_cast<int>(n[6]);
        Eigen::Isometry3d given;
        given.matrix() = Eigen::Map<const Eigen::Matrix<double, 4, 4, Eigen::RowMajor>>(T.data());
        given = hesfm::SelfCalibration::toTransform(error) * given;

        std::ifstream beliefs(argv[2], std::ios::binary);
        if (!beliefs) throw std::runtime_error(std::string("cannot open ") + argv[2]);
        const auto shape = readNpyHeader(beliefs);
        const int frames = static_cast<int>(n[1]);
        if (shape.size() != 4 || shape[0] != static_cast<size_t>(frames)) throw std::runtime_error("the two files have different frames");
        const size_t K = shape[1], rows = shape[2], cols = shape[3];
        const std::streampos data = beliefs.tellg();

        for (int k = 0; k < seeds; ++k, ++config.seed) {
            hesfm::SelfCalibration calibration(camera, given, config);
            std::vector<Eigen::half> plane(K * rows * cols);
            std::vector<float> grid(plane.size());
            for (int f = first; f < std::min(last, frames); f += step) {
                const auto range = std::equal_range(frame.begin(), frame.end(), f);
                std::vector<Eigen::Vector3f> a, b;
                for (auto it = range.first; it != range.second; ++it) {
                    const size_t i = 3 * static_cast<size_t>(it - frame.begin());
                    a.emplace_back(lidar[i], lidar[i + 1], lidar[i + 2]);
                    b.emplace_back(map[i], map[i + 1], map[i + 2]);
                }
                const size_t image = static_cast<size_t>((f + shift) % frames);
                beliefs.seekg(data + static_cast<std::streamoff>(image * plane.size() * sizeof(Eigen::half)));
                if (!beliefs.read(reinterpret_cast<char*>(plane.data()), static_cast<std::streamsize>(plane.size() * sizeof(Eigen::half))))
                    throw std::runtime_error("the belief file is too short");
                for (size_t c = 0; c < K; ++c)
                    for (size_t i = 0; i < rows * cols; ++i) grid[i * K + c] = static_cast<float>(plane[c * rows * cols + i]);
                calibration.addFrame(a, b, grid, static_cast<int>(rows), static_cast<int>(cols));
            }
            const auto begin = std::chrono::steady_clock::now();
            const auto r = calibration.run(start);
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
            const Correction& c = r.correction;
            std::printf("rotation %.2f %.2f %.2f deg  shift %.2f %.2f %.2f m  unexplained %.4f -> %.4f  rise %.1f %%  %s  "
                        "(%zu frames, %zu points, %zu cells, %d evaluations, %.1f s)\n",
                        c[0], c[1], c[2], c[3], c[4], c[5], r.before, r.after, 100.0 * r.rise,
                        r.accepted ? "accepted" : "REJECTED", r.frames, r.points, r.cells, r.evaluations, seconds);
            std::fflush(stdout);
            if (k == 0 && !json.empty()) {
                std::ofstream out(json);
                out.precision(12);
                out << "{\"correction\": [";
                for (int i = 0; i < 6; ++i) out << (i ? ", " : "") << c[i];
                out << "], \"camera_from_lidar\": [";
                for (int i = 0; i < 16; ++i) out << (i ? ", " : "") << r.camera_from_lidar.matrix()(i / 4, i % 4);
                out << "], \"unexplained\": [" << r.before << ", " << r.after << "], \"rise\": " << r.rise
                    << ", \"accepted\": " << (r.accepted ? "true" : "false") << "}\n";
                out.close();
                if (!out) throw std::runtime_error("cannot write " + json);
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "hesfm_calibrate: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
