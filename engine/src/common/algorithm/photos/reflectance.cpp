#include "common/algorithm/photos/reflectance.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

#include "base/utils/error.hpp"
#include "common/algorithm/markers/apriltag_decoder.hpp"
#include "common/algorithm/markers/marker_detector.hpp"

namespace alphashape {
namespace {

Eigen::Vector2d bilerp(const std::array<Eigen::Vector2d, 4>& quad, double u, double v) {
    // quad: 0 = (u 0, v 1), 1 = (u 1, v 1), 2 = (u 1, v 0), 3 = (u 0, v 0), i.e.
    // u runs along the bottom edge, v from the top edge (0) to the bottom (1).
    const Eigen::Vector2d top = quad[3] * (1.0 - u) + quad[2] * u;
    const Eigen::Vector2d bottom = quad[0] * (1.0 - u) + quad[1] * u;
    return top * (1.0 - v) + bottom * v;
}

double median_of(std::vector<double>& values) {
    const std::size_t mid = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid),
                     values.end());
    const double upper = values[mid];
    if (values.size() % 2 == 1) {
        return upper;
    }
    const double lower = *std::max_element(values.begin(),
                                           values.begin() + static_cast<std::ptrdiff_t>(mid));
    return 0.5 * (lower + upper);
}

}  // namespace

std::vector<double> reflectance_channel_wavelengths(int channels) {
    switch (channels) {
        case 1: return {550.0};
        case 2: return {550.0, 550.0};
        case 3: return {610.0, 540.0, 460.0};
        default: {
            std::vector<double> out{610.0, 540.0, 460.0};
            out.resize(static_cast<std::size_t>(std::max(channels, 0)), 550.0);
            return out;
        }
    }
}

std::optional<PanelDetection> locate_reflectance_panel(const Image& image, AprilTagFamily family,
                                                       double inset_px) {
    if (image.empty()) {
        return std::nullopt;
    }
    const FloatImage gray = image.to_luminance();
    QuadParams params;
    params.max_side = std::max(params.max_side, std::max(image.width(), image.height()));
    const std::vector<CodedTarget> tags = decode_tags(gray, family, -1, params);
    const CodedTarget* best = nullptr;
    for (const CodedTarget& tag : tags) {
        if (tag.has_corners && (best == nullptr || tag.radius_px > best->radius_px)) {
            best = &tag;
        }
    }
    if (best == nullptr) {
        return std::nullopt;
    }
    PanelDetection out;
    out.tag_id = best->code;
    out.tag_corners = best->corners;
    const auto& c = best->corners;
    out.panel_corners = {c[0] + (c[0] - c[3]), c[1] + (c[1] - c[2]), c[1], c[0]};

    const double side = (c[1] - c[0]).norm();
    if (!(side >= 4.0)) {
        return std::nullopt;
    }
    const double inset = std::min(std::max(inset_px, 0.0), 0.25 * side) / side;
    const int steps = std::clamp(static_cast<int>(side), 4, 160);
    std::vector<std::vector<double>> samples(static_cast<std::size_t>(image.channels()));
    for (int j = 0; j < steps; ++j) {
        const double v = inset + (1.0 - 2.0 * inset) * (static_cast<double>(j) + 0.5) / steps;
        for (int i = 0; i < steps; ++i) {
            const double u = inset + (1.0 - 2.0 * inset) * (static_cast<double>(i) + 0.5) / steps;
            const Eigen::Vector2d p = bilerp(out.panel_corners, u, v);
            const int x = static_cast<int>(std::floor(p.x()));
            const int y = static_cast<int>(std::floor(p.y()));
            if (x < 0 || y < 0 || x >= image.width() || y >= image.height()) {
                continue;
            }
            for (int ch = 0; ch < image.channels(); ++ch) {
                samples[static_cast<std::size_t>(ch)].push_back(
                    static_cast<double>(image.at(x, y, ch)));
            }
        }
    }
    if (samples[0].size() < 16) {
        return std::nullopt;  // the panel is (mostly) outside the frame
    }
    for (auto& channel : samples) {
        out.median_dn.push_back(median_of(channel));
    }
    return out;
}

std::vector<double> reflectance_gains(const ReflectancePanel& panel,
                                      const std::vector<double>& panel_dn, double black_level) {
    const std::vector<double> wavelengths =
        reflectance_channel_wavelengths(static_cast<int>(panel_dn.size()));
    std::vector<double> gains;
    for (std::size_t c = 0; c < panel_dn.size(); ++c) {
        const double signal = panel_dn[c] - black_level;
        if (!(signal > 0.0)) {
            throw ValueError("CalibrateReflectance: panel DN " + std::to_string(panel_dn[c]) +
                             " in channel " + std::to_string(c) +
                             " does not exceed the black level");
        }
        gains.push_back(panel.reflectance_at(wavelengths[c]) / signal);
    }
    return gains;
}

void apply_reflectance_gains(Image& image, const std::vector<double>& gains, double black_level) {
    const int channels = image.channels();
    for (int y = 0; y < image.height(); ++y) {
        for (int x = 0; x < image.width(); ++x) {
            for (int c = 0; c < channels; ++c) {
                const std::size_t k = std::min(static_cast<std::size_t>(c), gains.size() - 1);
                const double v = 255.0 * (static_cast<double>(image.at(x, y, c)) - black_level) *
                                 gains[k];
                image.at(x, y, c) = static_cast<std::uint8_t>(std::clamp(std::lround(v), 0L, 255L));
            }
        }
    }
}

std::string format_channel_values(const std::vector<double>& values) {
    std::string out;
    for (double v : values) {
        char buffer[40];
        std::snprintf(buffer, sizeof(buffer), "%.17g", v);
        if (!out.empty()) {
            out += ' ';
        }
        out += buffer;
    }
    return out;
}

std::vector<double> parse_channel_values(const std::string& text) {
    std::vector<double> out;
    std::istringstream stream(text);
    std::string token;
    while (stream >> token) {
        char* end = nullptr;
        const double v = std::strtod(token.c_str(), &end);
        if (end != token.c_str() + token.size() || !std::isfinite(v)) {
            return {};
        }
        out.push_back(v);
    }
    return out;
}

}  // namespace alphashape
