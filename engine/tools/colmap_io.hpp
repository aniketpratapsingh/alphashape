#pragma once

// colmap_io.hpp -- a small self-contained reader/writer for the COLMAP sparse
// model layout (cameras, images, points3D), in both the text and the binary
// encodings. Used by the SfM evaluation tool and its tests; the writers exist
// so a test can round-trip a synthetic model without any dataset.

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include <Eigen/Core>

namespace alphashape::eval {

struct ColmapCamera {
    std::uint32_t id = 0;
    std::string model;  ///< e.g. "PINHOLE", "SIMPLE_RADIAL", "OPENCV"
    std::uint64_t width = 0;
    std::uint64_t height = 0;
    std::vector<double> params;
};

struct ColmapPoint2D {
    double x = 0.0;
    double y = 0.0;
    std::int64_t point3d_id = -1;  ///< -1 = not triangulated
};

struct ColmapImage {
    std::uint32_t id = 0;
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();  ///< world -> camera
    Eigen::Vector3d t = Eigen::Vector3d::Zero();      ///< world -> camera
    std::uint32_t camera_id = 0;
    std::string name;
    std::vector<ColmapPoint2D> points2d;

    Eigen::Vector3d centre() const { return -R.transpose() * t; }
};

struct ColmapTrackElement {
    std::uint32_t image_id = 0;
    std::uint32_t point2d_index = 0;
};

struct ColmapPoint3D {
    std::uint64_t id = 0;
    Eigen::Vector3d xyz = Eigen::Vector3d::Zero();
    std::uint8_t rgb[3] = {0, 0, 0};
    double error = 0.0;
    std::vector<ColmapTrackElement> track;
};

struct ColmapModel {
    std::map<std::uint32_t, ColmapCamera> cameras;
    std::map<std::uint32_t, ColmapImage> images;
    std::map<std::uint64_t, ColmapPoint3D> points;
};

/// Number of parameters of a COLMAP camera model, or -1 for an unknown name.
int colmap_model_param_count(const std::string& model);

/// Read `dir`: cameras.bin/images.bin/points3D.bin when cameras.bin exists,
/// otherwise the .txt files. points3D is optional. Throws alphashape::Error on
/// a missing or malformed file.
ColmapModel read_colmap_model(const std::string& dir);
ColmapModel read_colmap_text(const std::string& dir);
ColmapModel read_colmap_binary(const std::string& dir);

void write_colmap_text(const ColmapModel& model, const std::string& dir);
void write_colmap_binary(const ColmapModel& model, const std::string& dir);

}  // namespace alphashape::eval
