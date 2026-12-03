#pragma once

// Point classes (WP-15.14). The classifier of M15 predicts one of these eighteen
// classes per point; M18 (WP-18.1) extends this header with the LAS 1.2 / 1.4
// code-set mapping, parsing and the persisted attribute sidecar.
//
// The numeric values are the class indices the trainer writes and the booster
// predicts: they are stable and part of the model-file contract.

#include <array>
#include <cstddef>
#include <cstdint>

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

/// The ASPRS LAS class code written for `c`, skeleton table (M18 completes the
/// 1.2 / 1.4 differences). Classes with no ASPRS code of their own (Car, Manmade)
/// map to 1 (Unclassified) until M18 decides their export.
constexpr std::array<std::uint8_t, kPointClassCount> kLasCodes = {
    0,   // Created
    1,   // Unclassified
    2,   // Ground
    3,   // LowVegetation
    4,   // MediumVegetation
    5,   // HighVegetation
    8,   // ModelKeyPoint
    9,   // Water
    11,  // RoadSurface
    12,  // OverlapPoints
    13,  // WireGuard
    14,  // WireConductor
    15,  // TransmissionTower
    16,  // WireConnector
    17,  // BridgeDeck
    18,  // HighNoise
    1,   // Car
    1,   // Manmade
};

constexpr std::uint8_t to_las_class(PointClass c) {
    return kLasCodes[static_cast<std::size_t>(c)];
}

}  // namespace alphashape
