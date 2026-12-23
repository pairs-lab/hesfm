/**
 * @file flight_link.cpp
 * @brief Folder exchange with the process that commands the vehicle.
 * @author Anonymous Authors
 * @date 2026
 */

#include "helix_sim/flight_link.h"

#include "helix_sim/json_min.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>

namespace helix_sim {

namespace {

namespace fs = std::filesystem;

std::string numbered(const char* stem, int n, const char* extension) {
    char name[64];
    std::snprintf(name, sizeof(name), "%s_%04d%s", stem, n, extension);
    return name;
}

/// Write under a temporary name, then rename: a reader never sees half a file.
bool writeWhole(const std::string& path, const std::string& text) {
    const std::string part = path + ".part";
    {
        std::ofstream out(part, std::ios::binary);
        out << text;
        if (!out) {
            return false;
        }
    }
    std::error_code ec;
    fs::rename(part, path, ec);
    return !ec;
}

bool fail(std::string* error, const std::string& message) {
    if (error != nullptr) {
        *error = message;
    }
    return false;
}

double numberOf(const JsonValue& object, const char* key, double fallback) {
    const JsonValue* v = object.find(key);
    return v != nullptr && v->isNumber() ? v->number : fallback;
}

}  // namespace

FolderFlightLink::FolderFlightLink(const std::string& folder, const CameraModel& camera,
                                   double frame_period, double timeout_s)
    : folder_(folder), camera_(camera), frame_period_(frame_period), timeout_s_(timeout_s) {}

bool FolderFlightLink::open(std::string* error) {
    std::error_code ec;
    fs::create_directories(folder_, ec);
    if (ec) {
        return fail(error, "cannot create " + folder_);
    }
    for (const fs::directory_entry& entry : fs::directory_iterator(folder_, ec)) {
        const std::string name = entry.path().filename().string();
        if (name.rfind("motion_", 0) == 0 || name.rfind("flown_", 0) == 0) {
            fs::remove(entry.path(), ec);
        }
    }
    count_ = 0;
    std::ostringstream s;
    s.precision(17);
    s << "{\"width\": " << camera_.width << ", \"height\": " << camera_.height
      << ", \"fx\": " << camera_.fx() << ", \"fy\": " << camera_.fy() << ", \"cx\": " << camera_.cx()
      << ", \"cy\": " << camera_.cy() << ", \"mount_pitch_deg\": " << camera_.mount_pitch_deg
      << ", \"frame_period\": " << frame_period_ << "}\n";
    return writeWhole(folder_ + "/session.json", s.str()) ||
           fail(error, "cannot write " + folder_ + "/session.json");
}

bool FolderFlightLink::fly(const FlightRequest& request, FlownMotion& flown, std::string* error) {
    const int n = count_++;
    std::ostringstream s;
    s.precision(17);
    s << "{\"id\": " << n << ", \"kind\": \"" << request.kind << "\", \"waypoints\": [";
    for (std::size_t i = 0; i < request.waypoints.size(); ++i) {
        s << (i > 0 ? ", [" : "[") << request.waypoints[i].x() << ", " << request.waypoints[i].y()
          << "]";
    }
    s << "], \"z\": " << request.z << ", \"yaw_from\": " << request.yaw_from
      << ", \"turn\": " << request.turn << ", \"start_time\": " << request.start_time
      << ", \"max_time\": ";
    if (std::isfinite(request.max_time)) {
        s << request.max_time;
    } else {
        s << "null";
    }
    s << ", \"model_time\": " << request.model_time << "}\n";
    if (!writeWhole(folder_ + "/" + numbered("motion", n, ".json"), s.str())) {
        return fail(error, "cannot write the request in " + folder_);
    }

    const std::string answer = folder_ + "/" + numbered("flown", n, ".json");
    const auto begin = std::chrono::steady_clock::now();
    while (!fs::exists(answer)) {
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count() >
            timeout_s_) {
            return fail(error, "no answer to " + numbered("motion", n, ".json"));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    JsonValue doc;
    std::string parse_error;
    if (!parseJsonFile(answer, doc, &parse_error)) {
        return fail(error, answer + ": " + parse_error);
    }
    const JsonValue* ok = doc.find("ok");
    if (ok == nullptr || !ok->boolean) {
        const JsonValue* message = doc.find("message");
        return fail(error, message != nullptr ? message->string : "the vehicle refused the motion");
    }
    const JsonValue* end = doc.find("end");
    const JsonValue* frames = doc.find("frames");
    if (end == nullptr || end->size() != 4 || frames == nullptr || !frames->isArray()) {
        return fail(error, answer + ": no end pose or no frames");
    }
    flown = FlownMotion();
    flown.duration = numberOf(doc, "duration", 0.0);
    flown.length = numberOf(doc, "length", 0.0);
    flown.turn = numberOf(doc, "turn", 0.0);
    flown.end.x = end->numberAt(0);
    flown.end.y = end->numberAt(1);
    flown.end.z = end->numberAt(2);
    flown.end.yaw = end->numberAt(3);

    std::ifstream ranges(folder_ + "/" + numbered("flown", n, ".bin"), std::ios::binary);
    const std::size_t pixels = static_cast<std::size_t>(camera_.numPixels());
    for (std::size_t i = 0; i < frames->elements.size(); ++i) {
        const JsonValue& f = frames->elements[i];  // time, arc, position, quaternion x y z w
        if (f.size() != 9) {
            return fail(error, answer + ": a frame needs 9 numbers");
        }
        FlownFrame frame;
        frame.time = f.numberAt(0);
        frame.arc = f.numberAt(1);
        frame.body_pose.translation() =
            Eigen::Vector3d(f.numberAt(2), f.numberAt(3), f.numberAt(4));
        frame.body_pose.linear() =
            Eigen::Quaterniond(f.numberAt(8), f.numberAt(5), f.numberAt(6), f.numberAt(7))
                .normalized()
                .toRotationMatrix();
        frame.range.resize(pixels);
        if (!ranges.read(reinterpret_cast<char*>(frame.range.data()),
                         static_cast<std::streamsize>(pixels * sizeof(float)))) {
            return fail(error, answer + ": the range file is too short");
        }
        flown.frames.push_back(std::move(frame));
    }
    return true;
}

}  // namespace helix_sim
