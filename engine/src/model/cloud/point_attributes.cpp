#include "model/cloud/point_attributes.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>

#include "base/utils/error.hpp"

namespace alphashape {
namespace {

// ASPRS codes shared by every revision, indexed by PointClass; Car and Manmade
// get version-specific codes (see to_las_class).
constexpr std::uint8_t kSharedCodes[kPointClassCount] = {
    0, 1, 2, 3, 4, 5, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 0, 0,
};

constexpr std::uint8_t car_code(LasVersion v) { return v == LasVersion::V1_2 ? 1 : 64; }
constexpr std::uint8_t manmade_code(LasVersion v) { return v == LasVersion::V1_2 ? 1 : 65; }

constexpr const char* kNames[kPointClassCount] = {
    "Created",         "Unclassified",      "Ground",       "LowVegetation",
    "MediumVegetation", "HighVegetation",   "ModelKeyPoint", "Water",
    "RoadSurface",     "OverlapPoints",     "WireGuard",    "WireConductor",
    "TransmissionTower", "WireConnector",   "BridgeDeck",   "HighNoise",
    "Car",             "Manmade",
};

std::string normalise(const std::string& text) {
    std::string out;
    for (const char ch : text) {
        if (ch == ' ' || ch == '_' || ch == '-') {
            continue;
        }
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return out;
}

}  // namespace

std::uint8_t to_las_class(PointClass c, LasVersion version) {
    if (c == PointClass::Car) {
        return car_code(version);
    }
    if (c == PointClass::Manmade) {
        return manmade_code(version);
    }
    return kSharedCodes[static_cast<std::size_t>(c)];
}

std::optional<PointClass> from_las_class(std::uint8_t code, LasVersion version) {
    if (version == LasVersion::V1_2 && code > 31) {
        return std::nullopt;
    }
    if (version == LasVersion::V1_4 && code == car_code(version)) {
        return PointClass::Car;
    }
    if (version == LasVersion::V1_4 && code == manmade_code(version)) {
        return PointClass::Manmade;
    }
    for (std::size_t i = 0; i < kPointClassCount; ++i) {
        if (i != static_cast<std::size_t>(PointClass::Car) &&
            i != static_cast<std::size_t>(PointClass::Manmade) && kSharedCodes[i] == code) {
            return static_cast<PointClass>(i);
        }
    }
    if (code == 6) {
        return PointClass::Manmade;  // ASPRS building
    }
    if (code == 7) {
        return PointClass::HighNoise;  // ASPRS low point (noise)
    }
    return std::nullopt;
}

const char* to_string(PointClass c) {
    const std::size_t i = static_cast<std::size_t>(c);
    return i < kPointClassCount ? kNames[i] : "Unknown";
}

std::optional<PointClass> parse_point_class(const std::string& text) {
    const std::string key = normalise(text);
    if (key.empty()) {
        return std::nullopt;
    }
    for (std::size_t i = 0; i < kPointClassCount; ++i) {
        if (normalise(kNames[i]) == key) {
            return static_cast<PointClass>(i);
        }
    }
    if (std::all_of(key.begin(), key.end(), [](char ch) { return ch >= '0' && ch <= '9'; }) &&
        key.size() <= 3) {
        const int value = std::stoi(key);
        if (value < static_cast<int>(kPointClassCount)) {
            return static_cast<PointClass>(value);
        }
    }
    return std::nullopt;
}

namespace cloud {

void validate_attributes(const PointCloud& cloud) {
    const std::size_t n = cloud.points.size();
    const auto check = [n](const char* name, std::size_t size, std::size_t per_point) {
        if (size != 0 && size != n * per_point) {
            throw ValueError(std::string("PointCloud: attribute \"") + name + "\" has " +
                             std::to_string(size) + " entries for " + std::to_string(n) +
                             " points");
        }
    };
    check("normals", cloud.normals.size(), 1);
    check("colours", cloud.colours.size(), 3);
    check("confidence", cloud.confidence.size(), 1);
    check("classes", cloud.classes.size(), 1);
    check("selected", cloud.selected.size(), 1);
    check("source_camera", cloud.source_camera.size(), 1);
    const LasAttributes& las = cloud.las_attributes;
    check("las intensity", las.intensity.size(), 1);
    check("las gps_time", las.gps_time.size(), 1);
    check("las return_number", las.return_number.size(), 1);
    check("las number_of_returns", las.number_of_returns.size(), 1);
    check("las flags", las.flags.size(), 1);
    check("las scanner_channel", las.scanner_channel.size(), 1);
    check("las scan_angle", las.scan_angle.size(), 1);
    check("las user_data", las.user_data.size(), 1);
    check("las point_source_id", las.point_source_id.size(), 1);
    check("las nir", las.nir.size(), 1);
}

std::uint64_t compute_classes_hash(const std::vector<std::uint8_t>& classes) {
    std::uint64_t h = 1469598103934665603ULL;
    const auto mix = [&h](std::uint8_t b) {
        h ^= b;
        h *= 1099511628211ULL;
    };
    std::uint64_t count = classes.size();
    for (int i = 0; i < 8; ++i) {
        mix(static_cast<std::uint8_t>(count & 0xFFU));
        count >>= 8U;
    }
    for (const std::uint8_t c : classes) {
        mix(c);
    }
    return h;
}

std::uint64_t compute_classes_hash(const PointCloud& cloud) {
    return compute_classes_hash(cloud.classes);
}

}  // namespace cloud
}  // namespace alphashape
