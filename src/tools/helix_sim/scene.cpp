/**
 * @file scene.cpp
 * @brief ScanNet scene loader (see scene.h).
 * @author Anonymous Authors
 * @date 2026
 */

#include "helix_sim/scene.h"

#include "helix_sim/json_min.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

namespace helix_sim {

namespace {

bool setError(std::string* error, const std::string& message) {
    if (error != nullptr) {
        *error = message;
    }
    return false;
}

bool fileExists(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return static_cast<bool>(in);
}

bool readFile(const std::string& path, std::string& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    if (size < 0) {
        return false;
    }
    in.seekg(0, std::ios::beg);
    out.resize(static_cast<std::size_t>(size));
    if (size > 0) {
        in.read(&out[0], size);
    }
    return static_cast<bool>(in);
}

const char* const kSun37Names[kNumSun37] = {
    "wall", "floor", "cabinet", "bed", "chair", "sofa", "table", "door",
    "window", "bookshelf", "picture", "counter", "blinds", "desk", "shelves",
    "curtain", "dresser", "pillow", "mirror", "floor_mat", "clothes",
    "ceiling", "books", "fridge", "tv", "paper", "towel", "shower_curtain",
    "box", "whiteboard", "person", "night_stand", "toilet", "sink", "lamp",
    "bathtub", "bag",
};

// ---------------------------------------------------------------------------
// PLY header
// ---------------------------------------------------------------------------

enum class PlyType { I8, U8, I16, U16, I32, U32, F32, F64, INVALID };

PlyType plyType(const std::string& name) {
    if (name == "char" || name == "int8") return PlyType::I8;
    if (name == "uchar" || name == "uint8") return PlyType::U8;
    if (name == "short" || name == "int16") return PlyType::I16;
    if (name == "ushort" || name == "uint16") return PlyType::U16;
    if (name == "int" || name == "int32") return PlyType::I32;
    if (name == "uint" || name == "uint32") return PlyType::U32;
    if (name == "float" || name == "float32") return PlyType::F32;
    if (name == "double" || name == "float64") return PlyType::F64;
    return PlyType::INVALID;
}

std::size_t plySize(PlyType type) {
    switch (type) {
        case PlyType::I8:
        case PlyType::U8:
            return 1;
        case PlyType::I16:
        case PlyType::U16:
            return 2;
        case PlyType::I32:
        case PlyType::U32:
        case PlyType::F32:
            return 4;
        case PlyType::F64:
            return 8;
        default:
            return 0;
    }
}

/// Read one little-endian scalar of `type` at `p` as a double.
double plyScalar(const char* p, PlyType type) {
    switch (type) {
        case PlyType::I8: { int8_t v; std::memcpy(&v, p, 1); return v; }
        case PlyType::U8: { uint8_t v; std::memcpy(&v, p, 1); return v; }
        case PlyType::I16: { int16_t v; std::memcpy(&v, p, 2); return v; }
        case PlyType::U16: { uint16_t v; std::memcpy(&v, p, 2); return v; }
        case PlyType::I32: { int32_t v; std::memcpy(&v, p, 4); return v; }
        case PlyType::U32: { uint32_t v; std::memcpy(&v, p, 4); return v; }
        case PlyType::F32: { float v; std::memcpy(&v, p, 4); return v; }
        case PlyType::F64: { double v; std::memcpy(&v, p, 8); return v; }
        default: return 0.0;
    }
}

struct PlyProperty {
    std::string name;
    PlyType type = PlyType::INVALID;        ///< scalar type, or list item type
    bool is_list = false;
    PlyType count_type = PlyType::INVALID;  ///< list count type
    std::size_t offset = 0;                 ///< byte offset in a scalar-only record
};

struct PlyElement {
    std::string name;
    std::size_t count = 0;
    std::vector<PlyProperty> properties;
    bool has_list = false;
    std::size_t stride = 0;  ///< record size when it has no list property
};

const PlyProperty* findProperty(const PlyElement& element, const std::string& name) {
    for (const auto& p : element.properties) {
        if (p.name == name) {
            return &p;
        }
    }
    return nullptr;
}

}  // namespace

// =============================================================================
// Label space
// =============================================================================

const char* sun37Name(int sun37) {
    if (sun37 < 0 || sun37 >= kNumSun37) {
        return "ignore";
    }
    return kSun37Names[sun37];
}

const std::vector<int>& protocolClasses() {
    static const std::vector<int> classes = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
                                             10, 11, 13, 15, 23, 27, 32, 33, 35};
    return classes;
}

// =============================================================================
// PLY
// =============================================================================

bool readPly(const std::string& path, PlyMesh& mesh, std::string* error) {
    mesh = PlyMesh();
    std::string buf;
    if (!readFile(path, buf)) {
        return setError(error, "cannot read " + path);
    }

    // ---- header ----
    const std::string end_tag = "end_header";
    const std::size_t end_pos = buf.find(end_tag);
    if (buf.compare(0, 3, "ply") != 0 || end_pos == std::string::npos) {
        return setError(error, path + ": not a PLY file");
    }
    std::size_t data_pos = buf.find('\n', end_pos);
    if (data_pos == std::string::npos) {
        return setError(error, path + ": truncated PLY header");
    }
    ++data_pos;

    std::vector<PlyElement> elements;
    bool binary_le = false;
    {
        std::istringstream header(buf.substr(0, end_pos));
        std::string line;
        while (std::getline(header, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            std::istringstream ls(line);
            std::string word;
            if (!(ls >> word)) {
                continue;
            }
            if (word == "format") {
                std::string format;
                ls >> format;
                binary_le = (format == "binary_little_endian");
            } else if (word == "element") {
                PlyElement e;
                if (!(ls >> e.name >> e.count)) {
                    return setError(error, path + ": bad element line: " + line);
                }
                elements.push_back(e);
            } else if (word == "property") {
                if (elements.empty()) {
                    return setError(error, path + ": property before any element");
                }
                PlyElement& e = elements.back();
                PlyProperty p;
                std::string type;
                ls >> type;
                if (type == "list") {
                    std::string count_type, item_type;
                    ls >> count_type >> item_type >> p.name;
                    p.is_list = true;
                    p.count_type = plyType(count_type);
                    p.type = plyType(item_type);
                    if (p.count_type == PlyType::INVALID || p.type == PlyType::INVALID) {
                        return setError(error, path + ": bad list property: " + line);
                    }
                    e.has_list = true;
                } else {
                    p.type = plyType(type);
                    ls >> p.name;
                    if (p.type == PlyType::INVALID || p.name.empty()) {
                        return setError(error, path + ": bad property: " + line);
                    }
                    p.offset = e.stride;
                    e.stride += plySize(p.type);
                }
                e.properties.push_back(p);
            }
        }
    }
    if (!binary_le) {
        return setError(error, path + ": only binary_little_endian PLY is supported");
    }

    // ---- body ----
    const char* data = buf.data();
    const std::size_t size = buf.size();
    std::size_t pos = data_pos;
    bool have_vertices = false;
    bool have_faces = false;

    for (const PlyElement& e : elements) {
        if (e.name == "vertex") {
            if (e.has_list) {
                return setError(error, path + ": list property in the vertex element");
            }
            const PlyProperty* px = findProperty(e, "x");
            const PlyProperty* py = findProperty(e, "y");
            const PlyProperty* pz = findProperty(e, "z");
            if (px == nullptr || py == nullptr || pz == nullptr) {
                return setError(error, path + ": vertex element without x y z");
            }
            if (e.stride == 0 || e.count > (size - pos) / e.stride) {
                return setError(error, path + ": truncated vertex data");
            }
            const PlyProperty* pr = findProperty(e, "red");
            const PlyProperty* pg = findProperty(e, "green");
            const PlyProperty* pb = findProperty(e, "blue");
            const PlyProperty* pl = findProperty(e, "label");
            const bool has_color = pr != nullptr && pg != nullptr && pb != nullptr;

            mesh.positions.resize(e.count);
            if (has_color) {
                mesh.colors.resize(e.count);
            }
            if (pl != nullptr) {
                mesh.labels.resize(e.count);
            }
            for (std::size_t i = 0; i < e.count; ++i) {
                const char* rec = data + pos + i * e.stride;
                mesh.positions[i] = Eigen::Vector3f(
                    static_cast<float>(plyScalar(rec + px->offset, px->type)),
                    static_cast<float>(plyScalar(rec + py->offset, py->type)),
                    static_cast<float>(plyScalar(rec + pz->offset, pz->type)));
                if (has_color) {
                    mesh.colors[i] = {
                        static_cast<uint8_t>(plyScalar(rec + pr->offset, pr->type)),
                        static_cast<uint8_t>(plyScalar(rec + pg->offset, pg->type)),
                        static_cast<uint8_t>(plyScalar(rec + pb->offset, pb->type))};
                }
                if (pl != nullptr) {
                    mesh.labels[i] =
                        static_cast<uint16_t>(plyScalar(rec + pl->offset, pl->type));
                }
            }
            pos += e.count * e.stride;
            have_vertices = true;
        } else if (e.name == "face") {
            if (e.properties.size() != 1 || !e.properties[0].is_list) {
                return setError(error, path + ": face element must be one index list");
            }
            const PlyProperty& p = e.properties[0];
            const std::size_t count_size = plySize(p.count_type);
            const std::size_t item_size = plySize(p.type);
            mesh.faces.resize(e.count);
            for (std::size_t i = 0; i < e.count; ++i) {
                if (pos + count_size > size) {
                    return setError(error, path + ": truncated face data");
                }
                const int n = static_cast<int>(plyScalar(data + pos, p.count_type));
                pos += count_size;
                if (n != 3) {
                    return setError(error, path + ": non-triangle face");
                }
                if (pos + 3 * item_size > size) {
                    return setError(error, path + ": truncated face data");
                }
                for (int k = 0; k < 3; ++k) {
                    mesh.faces[i][k] =
                        static_cast<int32_t>(plyScalar(data + pos + k * item_size, p.type));
                }
                pos += 3 * item_size;
            }
            have_faces = true;
        } else {
            if (have_vertices && have_faces) {
                break;  // nothing else is needed
            }
            if (e.has_list) {
                return setError(error, path + ": cannot skip list element '" + e.name + "'");
            }
            if (e.stride != 0 && e.count > (size - pos) / e.stride) {
                return setError(error, path + ": truncated element '" + e.name + "'");
            }
            pos += e.count * e.stride;
        }
    }
    if (!have_vertices || !have_faces) {
        return setError(error, path + ": missing vertex or face element");
    }
    const int32_t nv = static_cast<int32_t>(mesh.positions.size());
    for (const auto& f : mesh.faces) {
        for (int k = 0; k < 3; ++k) {
            if (f[k] < 0 || f[k] >= nv) {
                return setError(error, path + ": face index out of range");
            }
        }
    }
    return true;
}

// =============================================================================
// Scene
// =============================================================================

void Scene::computeBounds() {
    if (vertices.empty()) {
        bbox_min.setZero();
        bbox_max.setZero();
        return;
    }
    bbox_min = vertices[0];
    bbox_max = vertices[0];
    for (const auto& v : vertices) {
        bbox_min = bbox_min.cwiseMin(v);
        bbox_max = bbox_max.cwiseMax(v);
    }
}

const SceneInstance* Scene::findInstance(int object_id) const {
    auto it = std::lower_bound(
        instances.begin(), instances.end(), object_id,
        [](const SceneInstance& a, int id) { return a.object_id < id; });
    if (it == instances.end() || it->object_id != object_id) {
        return nullptr;
    }
    return &*it;
}

bool loadLabelTsv(const std::string& path, std::unordered_map<std::string, int>& raw_to_nyu40,
                  std::string* error) {
    raw_to_nyu40.clear();
    std::ifstream in(path);
    if (!in) {
        return setError(error, "cannot open " + path);
    }
    auto split = [](std::string line) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        std::vector<std::string> fields;
        std::size_t start = 0;
        while (true) {
            const std::size_t tab = line.find('\t', start);
            if (tab == std::string::npos) {
                fields.push_back(line.substr(start));
                break;
            }
            fields.push_back(line.substr(start, tab - start));
            start = tab + 1;
        }
        return fields;
    };
    std::string line;
    if (!std::getline(in, line)) {
        return setError(error, path + ": empty file");
    }
    const std::vector<std::string> header = split(line);
    int col_raw = -1;
    int col_nyu = -1;
    for (std::size_t i = 0; i < header.size(); ++i) {
        if (header[i] == "raw_category") col_raw = static_cast<int>(i);
        if (header[i] == "nyu40id") col_nyu = static_cast<int>(i);
    }
    if (col_raw < 0 || col_nyu < 0) {
        return setError(error, path + ": no raw_category / nyu40id column");
    }
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        const std::vector<std::string> f = split(line);
        if (static_cast<int>(f.size()) <= std::max(col_raw, col_nyu)) {
            return setError(error, path + ": short row: " + line);
        }
        char* end = nullptr;
        const long nyu = std::strtol(f[col_nyu].c_str(), &end, 10);
        if (end == f[col_nyu].c_str()) {
            return setError(error, path + ": bad nyu40id: " + line);
        }
        raw_to_nyu40[f[col_raw]] = static_cast<int>(nyu);
    }
    if (raw_to_nyu40.empty()) {
        return setError(error, path + ": no rows");
    }
    return true;
}

bool readAxisAlignment(const std::string& scene_txt_path, Eigen::Matrix4d& alignment,
                       std::string* error) {
    std::ifstream in(scene_txt_path);
    if (!in) {
        return setError(error, "cannot open " + scene_txt_path);
    }
    std::string line;
    while (std::getline(in, line)) {
        if (line.compare(0, 13, "axisAlignment") != 0) {
            continue;
        }
        const std::size_t eq = line.find('=');
        if (eq == std::string::npos) {
            break;
        }
        std::istringstream ss(line.substr(eq + 1));
        Eigen::Matrix4d m;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                if (!(ss >> m(r, c))) {
                    return setError(error, scene_txt_path + ": axisAlignment needs 16 numbers");
                }
            }
        }
        alignment = m;
        return true;
    }
    return setError(error, scene_txt_path + ": no axisAlignment line");
}

bool loadScanNetScene(const SceneLoadOptions& options, Scene& scene, std::string* error) {
    scene = Scene();
    scene.name = options.scan;
    const std::string dir = options.scannet_root + "/scans/" + options.scan + "/";
    const std::string mesh_path = dir + options.scan + "_vh_clean_2.ply";
    const std::string labels_path = dir + options.scan + "_vh_clean_2.labels.ply";
    const std::string agg_path = dir + options.scan + ".aggregation.json";
    const std::string segs_path = dir + options.scan + "_vh_clean_2.0.010000.segs.json";
    const std::string txt_path = dir + options.scan + ".txt";
    const std::string tsv_path = options.scannet_root + "/scannetv2-labels.combined.tsv";

    // ---- geometry ----
    PlyMesh mesh;
    if (!readPly(mesh_path, mesh, error)) {
        return false;
    }
    const std::size_t nv = mesh.positions.size();
    scene.faces = std::move(mesh.faces);
    scene.colors = std::move(mesh.colors);
    if (scene.colors.empty()) {
        scene.colors.assign(nv, {128, 128, 128});
    }

    // ---- rebuilt labels and instances: aggregation + segs + tsv ----
    std::unordered_map<std::string, int> raw_to_nyu40;
    if (!loadLabelTsv(tsv_path, raw_to_nyu40, error)) {
        return false;
    }
    JsonValue segs;
    JsonValue agg;
    if (!parseJsonFile(segs_path, segs, error) || !parseJsonFile(agg_path, agg, error)) {
        return false;
    }
    const JsonValue* seg_indices = segs.find("segIndices");
    if (seg_indices == nullptr || !seg_indices->isArray() || seg_indices->size() != nv) {
        return setError(error, segs_path + ": segIndices missing or not one per vertex");
    }
    const JsonValue* groups = agg.find("segGroups");
    if (groups == nullptr || !groups->isArray()) {
        return setError(error, agg_path + ": no segGroups array");
    }

    struct SegmentOwner {
        int object_id;
        int nyu40;
    };
    std::unordered_map<long long, SegmentOwner> segment_owner;  // lookups only
    for (std::size_t g = 0; g < groups->size(); ++g) {
        const JsonValue* group = groups->at(g);
        if (group == nullptr || !group->isObject()) {
            return setError(error, agg_path + ": segGroups entry is not an object");
        }
        const JsonValue* object_id = group->find("objectId");
        const JsonValue* label = group->find("label");
        const JsonValue* segments = group->find("segments");
        if (object_id == nullptr || !object_id->isNumber() || label == nullptr ||
            !label->isString() || segments == nullptr || !segments->isArray()) {
            return setError(error, agg_path + ": segGroup without objectId / label / segments");
        }
        SceneInstance inst;
        inst.object_id = static_cast<int>(object_id->number);
        inst.raw_label = label->string;
        const auto it = raw_to_nyu40.find(inst.raw_label);
        if (it == raw_to_nyu40.end()) {
            ++scene.num_unknown_raw_labels;
            inst.nyu40 = 0;
        } else {
            inst.nyu40 = it->second;
        }
        inst.sun37 = nyu40ToSun37(inst.nyu40);
        for (std::size_t s = 0; s < segments->size(); ++s) {
            const long long seg = static_cast<long long>(segments->numberAt(s, -1.0));
            const SegmentOwner owner{inst.object_id, inst.nyu40};
            auto ins = segment_owner.emplace(seg, owner);
            if (!ins.second) {
                // Listed by an earlier group too: the later group wins.
                ++scene.num_duplicate_segments;
                ins.first->second = owner;
            }
        }
        scene.instances.push_back(std::move(inst));
    }
    std::sort(scene.instances.begin(), scene.instances.end(),
              [](const SceneInstance& a, const SceneInstance& b) {
                  return a.object_id < b.object_id;
              });
    for (std::size_t i = 1; i < scene.instances.size(); ++i) {
        if (scene.instances[i].object_id == scene.instances[i - 1].object_id) {
            return setError(error, agg_path + ": duplicate objectId");
        }
    }

    std::vector<uint16_t> rebuilt(nv, 0);
    scene.vertex_instance.assign(nv, -1);
    for (std::size_t i = 0; i < nv; ++i) {
        const long long seg = static_cast<long long>(seg_indices->numberAt(i, -1.0));
        const auto it = segment_owner.find(seg);
        if (it != segment_owner.end()) {
            rebuilt[i] = static_cast<uint16_t>(it->second.nyu40);
            scene.vertex_instance[i] = it->second.object_id;
        }
    }

    // ---- labels.ply ----
    const bool have_labels_ply = fileExists(labels_path);
    if (options.label_source == LabelSource::LABELS_PLY && !have_labels_ply) {
        return setError(error, "missing " + labels_path);
    }
    std::vector<uint16_t> from_ply;
    if (have_labels_ply) {
        PlyMesh labels_mesh;
        if (!readPly(labels_path, labels_mesh, error)) {
            return false;
        }
        if (labels_mesh.labels.size() != nv || labels_mesh.faces.size() != scene.faces.size()) {
            return setError(error, labels_path + ": topology differs from the geometry mesh");
        }
        for (std::size_t i = 0; i < nv; ++i) {
            if (labels_mesh.positions[i] != mesh.positions[i]) {
                return setError(error, labels_path + ": vertices differ from the geometry mesh");
            }
        }
        from_ply = std::move(labels_mesh.labels);
        std::size_t agree = 0;
        for (std::size_t i = 0; i < nv; ++i) {
            agree += (from_ply[i] == rebuilt[i]) ? 1U : 0U;
        }
        scene.rebuilt_vs_labels_ply = nv > 0 ? static_cast<double>(agree) / nv : 1.0;
    }
    const bool use_ply = have_labels_ply && options.label_source != LabelSource::REBUILT;
    scene.label_source = use_ply ? LabelSource::LABELS_PLY : LabelSource::REBUILT;
    scene.vertex_nyu40 = use_ply ? std::move(from_ply) : std::move(rebuilt);
    scene.vertex_sun37.resize(nv);
    for (std::size_t i = 0; i < nv; ++i) {
        scene.vertex_sun37[i] = nyu40ToSun37(scene.vertex_nyu40[i]);
    }

    // ---- axis alignment ----
    if (options.apply_axis_alignment) {
        if (!readAxisAlignment(txt_path, scene.axis_alignment, error)) {
            return false;
        }
    }
    const Eigen::Matrix3d rot = scene.axis_alignment.topLeftCorner<3, 3>();
    const Eigen::Vector3d trans = scene.axis_alignment.topRightCorner<3, 1>();
    scene.vertices.resize(nv);
    for (std::size_t i = 0; i < nv; ++i) {
        scene.vertices[i] = (rot * mesh.positions[i].cast<double>() + trans).cast<float>();
    }
    scene.computeBounds();

    // ---- per-instance statistics ----
    std::vector<Eigen::Vector3d> sums(scene.instances.size(), Eigen::Vector3d::Zero());
    const float big = std::numeric_limits<float>::max();
    for (auto& inst : scene.instances) {
        inst.bbox_min = Eigen::Vector3f::Constant(big);
        inst.bbox_max = Eigen::Vector3f::Constant(-big);
    }
    for (std::size_t i = 0; i < nv; ++i) {
        const int id = scene.vertex_instance[i];
        if (id < 0) {
            continue;
        }
        const SceneInstance* found = scene.findInstance(id);
        const std::size_t k = static_cast<std::size_t>(found - scene.instances.data());
        SceneInstance& inst = scene.instances[k];
        ++inst.num_vertices;
        sums[k] += scene.vertices[i].cast<double>();
        inst.bbox_min = inst.bbox_min.cwiseMin(scene.vertices[i]);
        inst.bbox_max = inst.bbox_max.cwiseMax(scene.vertices[i]);
    }
    for (std::size_t k = 0; k < scene.instances.size(); ++k) {
        SceneInstance& inst = scene.instances[k];
        if (inst.num_vertices > 0) {
            inst.centroid = (sums[k] / inst.num_vertices).cast<float>();
        } else {
            inst.bbox_min.setZero();
            inst.bbox_max.setZero();
        }
    }
    return true;
}

}  // namespace helix_sim
