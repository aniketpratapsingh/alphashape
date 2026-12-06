#include "colmap_io.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>

#include <Eigen/Geometry>

#include "base/utils/error.hpp"

namespace alphashape::eval {

namespace {

namespace fs = std::filesystem;

struct ModelInfo {
    int id;
    const char* name;
    int params;
};

constexpr ModelInfo kModels[] = {
    {0, "SIMPLE_PINHOLE", 3},        {1, "PINHOLE", 4},
    {2, "SIMPLE_RADIAL", 4},         {3, "RADIAL", 5},
    {4, "OPENCV", 8},                {5, "OPENCV_FISHEYE", 8},
    {6, "FULL_OPENCV", 12},          {7, "FOV", 5},
    {8, "SIMPLE_RADIAL_FISHEYE", 4}, {9, "RADIAL_FISHEYE", 5},
    {10, "THIN_PRISM_FISHEYE", 12},
};

const ModelInfo* model_by_id(int id) {
    for (const ModelInfo& m : kModels) {
        if (m.id == id) {
            return &m;
        }
    }
    return nullptr;
}

const ModelInfo* model_by_name(const std::string& name) {
    for (const ModelInfo& m : kModels) {
        if (name == m.name) {
            return &m;
        }
    }
    return nullptr;
}

template <typename T>
T read_pod(std::istream& in, const char* what) {
    T value{};
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in) {
        throw Error(std::string("COLMAP binary file truncated while reading ") + what);
    }
    return value;
}

template <typename T>
void write_pod(std::ostream& out, T value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

std::ifstream open_in(const fs::path& path, bool binary) {
    std::ifstream in(path, binary ? std::ios::binary : std::ios::in);
    if (!in) {
        throw Error("cannot open " + path.string());
    }
    return in;
}

std::ofstream open_out(const fs::path& path, bool binary) {
    std::ofstream out(path, binary ? std::ios::binary : std::ios::out);
    if (!out) {
        throw Error("cannot write " + path.string());
    }
    return out;
}

Eigen::Matrix3d rotation_from_wxyz(double w, double x, double y, double z) {
    Eigen::Quaterniond q(w, x, y, z);
    if (q.norm() == 0.0) {
        throw Error("COLMAP image with a zero quaternion");
    }
    q.normalize();
    return q.toRotationMatrix();
}

std::string trim(const std::string& s) {
    const char* ws = " \t\r\n";
    const std::size_t b = s.find_first_not_of(ws);
    if (b == std::string::npos) {
        return "";
    }
    return s.substr(b, s.find_last_not_of(ws) - b + 1);
}

}  // namespace

int colmap_model_param_count(const std::string& model) {
    const ModelInfo* m = model_by_name(model);
    return m ? m->params : -1;
}

ColmapModel read_colmap_text(const std::string& dir) {
    ColmapModel model;
    const fs::path root(dir);

    {
        std::ifstream in = open_in(root / "cameras.txt", false);
        std::string line;
        while (std::getline(in, line)) {
            line = trim(line);
            if (line.empty() || line[0] == '#') {
                continue;
            }
            std::istringstream ss(line);
            ColmapCamera cam;
            ss >> cam.id >> cam.model >> cam.width >> cam.height;
            if (!ss) {
                throw Error("malformed cameras.txt line: " + line);
            }
            double v = 0.0;
            while (ss >> v) {
                cam.params.push_back(v);
            }
            const int expected = colmap_model_param_count(cam.model);
            if (expected >= 0 && static_cast<int>(cam.params.size()) != expected) {
                throw Error("cameras.txt: wrong parameter count for " + cam.model);
            }
            model.cameras[cam.id] = cam;
        }
    }

    {
        std::ifstream in = open_in(root / "images.txt", false);
        std::string line;
        while (std::getline(in, line)) {
            const std::string header = trim(line);
            if (header.empty() || header[0] == '#') {
                continue;
            }
            std::istringstream ss(header);
            ColmapImage img;
            double qw = 0, qx = 0, qy = 0, qz = 0;
            ss >> img.id >> qw >> qx >> qy >> qz >> img.t.x() >> img.t.y() >> img.t.z() >>
                img.camera_id >> img.name;
            if (!ss) {
                throw Error("malformed images.txt line: " + header);
            }
            img.R = rotation_from_wxyz(qw, qx, qy, qz);
            // The next line (possibly empty) holds the 2-D observations.
            std::string obs;
            std::getline(in, obs);
            std::istringstream os(obs);
            double x = 0, y = 0;
            long long pid = 0;
            while (os >> x >> y >> pid) {
                img.points2d.push_back({x, y, pid});
            }
            model.images[img.id] = std::move(img);
        }
    }

    const fs::path pts = root / "points3D.txt";
    if (fs::exists(pts)) {
        std::ifstream in = open_in(pts, false);
        std::string line;
        while (std::getline(in, line)) {
            line = trim(line);
            if (line.empty() || line[0] == '#') {
                continue;
            }
            std::istringstream ss(line);
            ColmapPoint3D p;
            int r = 0, g = 0, b = 0;
            ss >> p.id >> p.xyz.x() >> p.xyz.y() >> p.xyz.z() >> r >> g >> b >> p.error;
            if (!ss) {
                throw Error("malformed points3D.txt line: " + line);
            }
            p.rgb[0] = static_cast<std::uint8_t>(r);
            p.rgb[1] = static_cast<std::uint8_t>(g);
            p.rgb[2] = static_cast<std::uint8_t>(b);
            ColmapTrackElement te;
            while (ss >> te.image_id >> te.point2d_index) {
                p.track.push_back(te);
            }
            model.points[p.id] = std::move(p);
        }
    }
    return model;
}

ColmapModel read_colmap_binary(const std::string& dir) {
    ColmapModel model;
    const fs::path root(dir);

    {
        std::ifstream in = open_in(root / "cameras.bin", true);
        const auto n = read_pod<std::uint64_t>(in, "camera count");
        for (std::uint64_t i = 0; i < n; ++i) {
            ColmapCamera cam;
            cam.id = read_pod<std::uint32_t>(in, "camera id");
            const auto model_id = read_pod<std::int32_t>(in, "camera model");
            const ModelInfo* info = model_by_id(model_id);
            if (info == nullptr) {
                throw Error("cameras.bin: unknown camera model id " + std::to_string(model_id));
            }
            cam.model = info->name;
            cam.width = read_pod<std::uint64_t>(in, "camera width");
            cam.height = read_pod<std::uint64_t>(in, "camera height");
            for (int k = 0; k < info->params; ++k) {
                cam.params.push_back(read_pod<double>(in, "camera parameter"));
            }
            model.cameras[cam.id] = cam;
        }
    }

    {
        std::ifstream in = open_in(root / "images.bin", true);
        const auto n = read_pod<std::uint64_t>(in, "image count");
        for (std::uint64_t i = 0; i < n; ++i) {
            ColmapImage img;
            img.id = read_pod<std::uint32_t>(in, "image id");
            const double qw = read_pod<double>(in, "quaternion");
            const double qx = read_pod<double>(in, "quaternion");
            const double qy = read_pod<double>(in, "quaternion");
            const double qz = read_pod<double>(in, "quaternion");
            img.R = rotation_from_wxyz(qw, qx, qy, qz);
            for (int k = 0; k < 3; ++k) {
                img.t[k] = read_pod<double>(in, "translation");
            }
            img.camera_id = read_pod<std::uint32_t>(in, "image camera id");
            char c = 0;
            while (true) {
                in.read(&c, 1);
                if (!in) {
                    throw Error("images.bin truncated in an image name");
                }
                if (c == '\0') {
                    break;
                }
                img.name.push_back(c);
            }
            const auto np = read_pod<std::uint64_t>(in, "point2D count");
            if (np > (1ULL << 32)) {
                throw Error("images.bin: implausible point count");
            }
            for (std::uint64_t k = 0; k < np; ++k) {
                ColmapPoint2D p;
                p.x = read_pod<double>(in, "point2D");
                p.y = read_pod<double>(in, "point2D");
                p.point3d_id = read_pod<std::int64_t>(in, "point3D id");
                img.points2d.push_back(p);
            }
            model.images[img.id] = std::move(img);
        }
    }

    const fs::path pts = root / "points3D.bin";
    if (fs::exists(pts)) {
        std::ifstream in = open_in(pts, true);
        const auto n = read_pod<std::uint64_t>(in, "point count");
        for (std::uint64_t i = 0; i < n; ++i) {
            ColmapPoint3D p;
            p.id = read_pod<std::uint64_t>(in, "point id");
            for (int k = 0; k < 3; ++k) {
                p.xyz[k] = read_pod<double>(in, "point xyz");
            }
            for (int k = 0; k < 3; ++k) {
                p.rgb[k] = read_pod<std::uint8_t>(in, "point colour");
            }
            p.error = read_pod<double>(in, "point error");
            const auto len = read_pod<std::uint64_t>(in, "track length");
            if (len > (1ULL << 32)) {
                throw Error("points3D.bin: implausible track length");
            }
            for (std::uint64_t k = 0; k < len; ++k) {
                ColmapTrackElement te;
                te.image_id = read_pod<std::uint32_t>(in, "track image");
                te.point2d_index = read_pod<std::uint32_t>(in, "track index");
                p.track.push_back(te);
            }
            model.points[p.id] = std::move(p);
        }
    }
    return model;
}

ColmapModel read_colmap_model(const std::string& dir) {
    if (fs::exists(fs::path(dir) / "cameras.bin")) {
        return read_colmap_binary(dir);
    }
    return read_colmap_text(dir);
}

void write_colmap_text(const ColmapModel& model, const std::string& dir) {
    const fs::path root(dir);
    fs::create_directories(root);
    constexpr int kDigits = std::numeric_limits<double>::max_digits10;

    {
        std::ofstream out = open_out(root / "cameras.txt", false);
        out << std::setprecision(kDigits);
        out << "# Camera list\n";
        for (const auto& [id, cam] : model.cameras) {
            out << id << ' ' << cam.model << ' ' << cam.width << ' ' << cam.height;
            for (double v : cam.params) {
                out << ' ' << v;
            }
            out << '\n';
        }
    }
    {
        std::ofstream out = open_out(root / "images.txt", false);
        out << std::setprecision(kDigits);
        out << "# Image list\n";
        for (const auto& [id, img] : model.images) {
            const Eigen::Quaterniond q(img.R);
            out << id << ' ' << q.w() << ' ' << q.x() << ' ' << q.y() << ' ' << q.z() << ' '
                << img.t.x() << ' ' << img.t.y() << ' ' << img.t.z() << ' ' << img.camera_id
                << ' ' << img.name << '\n';
            bool first = true;
            for (const ColmapPoint2D& p : img.points2d) {
                out << (first ? "" : " ") << p.x << ' ' << p.y << ' ' << p.point3d_id;
                first = false;
            }
            out << '\n';
        }
    }
    {
        std::ofstream out = open_out(root / "points3D.txt", false);
        out << std::setprecision(kDigits);
        out << "# 3D point list\n";
        for (const auto& [id, p] : model.points) {
            out << id << ' ' << p.xyz.x() << ' ' << p.xyz.y() << ' ' << p.xyz.z() << ' '
                << static_cast<int>(p.rgb[0]) << ' ' << static_cast<int>(p.rgb[1]) << ' '
                << static_cast<int>(p.rgb[2]) << ' ' << p.error;
            for (const ColmapTrackElement& te : p.track) {
                out << ' ' << te.image_id << ' ' << te.point2d_index;
            }
            out << '\n';
        }
    }
}

void write_colmap_binary(const ColmapModel& model, const std::string& dir) {
    const fs::path root(dir);
    fs::create_directories(root);

    {
        std::ofstream out = open_out(root / "cameras.bin", true);
        write_pod<std::uint64_t>(out, model.cameras.size());
        for (const auto& [id, cam] : model.cameras) {
            const ModelInfo* info = model_by_name(cam.model);
            if (info == nullptr) {
                throw Error("unknown camera model " + cam.model);
            }
            write_pod<std::uint32_t>(out, id);
            write_pod<std::int32_t>(out, info->id);
            write_pod<std::uint64_t>(out, cam.width);
            write_pod<std::uint64_t>(out, cam.height);
            for (double v : cam.params) {
                write_pod<double>(out, v);
            }
        }
    }
    {
        std::ofstream out = open_out(root / "images.bin", true);
        write_pod<std::uint64_t>(out, model.images.size());
        for (const auto& [id, img] : model.images) {
            const Eigen::Quaterniond q(img.R);
            write_pod<std::uint32_t>(out, id);
            write_pod<double>(out, q.w());
            write_pod<double>(out, q.x());
            write_pod<double>(out, q.y());
            write_pod<double>(out, q.z());
            for (int k = 0; k < 3; ++k) {
                write_pod<double>(out, img.t[k]);
            }
            write_pod<std::uint32_t>(out, img.camera_id);
            out.write(img.name.c_str(), static_cast<std::streamsize>(img.name.size() + 1));
            write_pod<std::uint64_t>(out, img.points2d.size());
            for (const ColmapPoint2D& p : img.points2d) {
                write_pod<double>(out, p.x);
                write_pod<double>(out, p.y);
                write_pod<std::int64_t>(out, p.point3d_id);
            }
        }
    }
    {
        std::ofstream out = open_out(root / "points3D.bin", true);
        write_pod<std::uint64_t>(out, model.points.size());
        for (const auto& [id, p] : model.points) {
            write_pod<std::uint64_t>(out, id);
            for (int k = 0; k < 3; ++k) {
                write_pod<double>(out, p.xyz[k]);
            }
            for (int k = 0; k < 3; ++k) {
                write_pod<std::uint8_t>(out, p.rgb[k]);
            }
            write_pod<double>(out, p.error);
            write_pod<std::uint64_t>(out, p.track.size());
            for (const ColmapTrackElement& te : p.track) {
                write_pod<std::uint32_t>(out, te.image_id);
                write_pod<std::uint32_t>(out, te.point2d_index);
            }
        }
    }
}

}  // namespace alphashape::eval
