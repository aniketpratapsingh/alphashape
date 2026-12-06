#pragma once

// Point classes. The classifier predicts one of these eighteen classes per
// point; this header also holds the LAS 1.2 / 1.4 code-set mapping, name
// parsing and per-point attribute validation.
//
// The numeric values are the class indices the trainer writes and the booster
// predicts: they are stable and part of the model-file contract.

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "model/mesh/point_cloud.hpp"

namespace alphashape {

enum class PointClass : std::uint8_t {
    Created = 0,
    Unclassified = 1,
    Ground = 2,
    LowVegetation = 3,
    MediumVegetation = 4,
    HighVegetation = 5,
    ModelKeyPoint = 6,
    Water = 7,
    RoadSurface = 8,
    OverlapPoints = 9,
    WireGuard = 10,
    WireConductor = 11,
    TransmissionTower = 12,
    WireConnector = 13,
    BridgeDeck = 14,
    HighNoise = 15,
    Car = 16,
    Manmade = 17,
};

/// Number of point classes (the width of the classifier's probability vector).
constexpr std::size_t kPointClassCount = 18;

/// Raw class value of `c` (index into the classifier output).
constexpr std::uint8_t class_index(PointClass c) { return static_cast<std::uint8_t>(c); }

/// LAS point-format revisions whose class code sets differ.
enum class LasVersion { V1_2, V1_4 };

/// The class code written to a LAS file of the given revision. The ASPRS codes
/// 0..18 are shared; Car and Manmade have no ASPRS code, so they use 19 / 20
/// (reserved, but inside the 5-bit class field) for 1.2 and the user-definable
/// 64 / 65 for 1.4. Every class therefore round-trips through from_las_class.
std::uint8_t to_las_class(PointClass c, LasVersion version = LasVersion::V1_4);

/// The class for a LAS code, or nullopt for a code with no counterpart. For 1.4
/// code 0 (created, never classified) and 1 (unclassified) stay distinct; 6
/// (building) maps to Manmade and 7 (low point) to HighNoise on import only.
/// Codes of 1.2 files are limited to 5 bits, so values above 31 are rejected.
std::optional<PointClass> from_las_class(std::uint8_t code, LasVersion version = LasVersion::V1_4);

/// Display name of a class ("Ground", "HighVegetation", ...).
const char* to_string(PointClass c);

/// Parses a class name (case-insensitive, spaces/underscores/dashes ignored) or a
/// decimal class index; nullopt when unrecognised.
std::optional<PointClass> parse_point_class(const std::string& text);

}  // namespace alphashape

namespace alphashape::cloud {

/// Throws ValueError when any per-point attribute vector of `cloud` is neither
/// empty nor of the proper size (N, or 3N for colours, N for the rest).
void validate_attributes(const PointCloud& cloud);

/// A 64-bit hash (FNV-1a over the count and the class bytes) used to detect that
/// a cloud's classification changed since a derived product was built.
std::uint64_t compute_classes_hash(const std::vector<std::uint8_t>& classes);
std::uint64_t compute_classes_hash(const PointCloud& cloud);

}  // namespace alphashape::cloud
