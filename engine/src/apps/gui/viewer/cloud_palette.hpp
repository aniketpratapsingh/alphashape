#pragma once

// The class palette of the point-cloud "Classes" display mode.
//
// One fixed sRGB colour per point class, indexed by the class value (0..17, the order of
// PointClass). The table is ours: it is documented here and checked by a test, which requires
// every pair of colours to differ by more than kMinPaletteDeltaE in CIE L*a*b* (CIE76, D65), so
// no two classes can be mistaken for each other on screen. Grey is reserved for the two
// "no information" classes (Created, Unclassified) and the road surface; vegetation runs through
// three greens by height; the rest are spread over the remaining hues.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include <Eigen/Core>

#include "model/cloud/point_attributes.hpp"

namespace alphashape::gui {

using PaletteColour = std::array<std::uint8_t, 3>;

/// Palette entries as 8-bit sRGB, indexed by class value.
inline constexpr std::array<PaletteColour, kPointClassCount> kClassPalette = {{
    {{0x4D, 0x4D, 0x4D}},  // 0  Created
    {{0xBD, 0xBD, 0xBD}},  // 1  Unclassified
    {{0xA0, 0x70, 0x2F}},  // 2  Ground
    {{0xB4, 0xE0, 0x6A}},  // 3  LowVegetation
    {{0x3F, 0xAE, 0x49}},  // 4  MediumVegetation
    {{0x0B, 0x5D, 0x2A}},  // 5  HighVegetation
    {{0xE0, 0x40, 0xFB}},  // 6  ModelKeyPoint
    {{0x2F, 0x6F, 0xE0}},  // 7  Water
    {{0x7A, 0x7F, 0x8C}},  // 8  RoadSurface
    {{0xF2, 0xF2, 0xC0}},  // 9  OverlapPoints
    {{0xFF, 0x8A, 0x00}},  // 10 WireGuard
    {{0xFF, 0xD4, 0x00}},  // 11 WireConductor
    {{0x8B, 0x1A, 0x1A}},  // 12 TransmissionTower
    {{0x00, 0xC2, 0xC7}},  // 13 WireConnector
    {{0x6A, 0x4F, 0xA3}},  // 14 BridgeDeck
    {{0xFF, 0x2A, 0x2A}},  // 15 HighNoise
    {{0xFF, 0x7F, 0xA8}},  // 16 Car
    {{0x8F, 0xA8, 0xFF}},  // 17 Manmade
}};

/// The smallest CIE76 colour difference allowed between two palette entries.
inline constexpr double kMinPaletteDeltaE = 20.0;

/// Palette colour of a class value as floats in 0..1. A value outside 0..17 draws as
/// Unclassified, so a stray byte never indexes past the table.
inline Eigen::Vector3f class_colour(std::uint8_t class_value) {
    const std::size_t index = class_value < kPointClassCount
                                  ? static_cast<std::size_t>(class_value)
                                  : static_cast<std::size_t>(PointClass::Unclassified);
    const PaletteColour& rgb = kClassPalette[index];
    return Eigen::Vector3f(static_cast<float>(rgb[0]) / 255.0F, static_cast<float>(rgb[1]) / 255.0F,
                           static_cast<float>(rgb[2]) / 255.0F);
}

/// CIE L*a*b* (D65) of an sRGB colour given as 8-bit components.
inline Eigen::Vector3d palette_lab(const PaletteColour& rgb) {
    const auto linear = [](double c) {
        return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
    };
    const double r = linear(static_cast<double>(rgb[0]) / 255.0);
    const double g = linear(static_cast<double>(rgb[1]) / 255.0);
    const double b = linear(static_cast<double>(rgb[2]) / 255.0);
    const double x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b;
    const double y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
    const double z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b;
    const auto f = [](double t) {
        return t > 216.0 / 24389.0 ? std::cbrt(t) : (24389.0 / 27.0 * t + 16.0) / 116.0;
    };
    const double fx = f(x / 0.95047);
    const double fy = f(y);
    const double fz = f(z / 1.08883);
    return Eigen::Vector3d(116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz));
}

/// CIE76 colour difference between two palette entries.
inline double palette_delta_e(const PaletteColour& a, const PaletteColour& b) {
    return (palette_lab(a) - palette_lab(b)).norm();
}

}  // namespace alphashape::gui
