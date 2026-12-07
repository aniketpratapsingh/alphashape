#include "common/algorithm/mesh/refine_cost.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace alphashape {
namespace {

/// Largest supported patch half-width: (2 * 7 + 1)^2 = 225 samples.
constexpr int kMaxHalf = 7;
constexpr std::size_t kMaxSamples = static_cast<std::size_t>((2 * kMaxHalf + 1) * (2 * kMaxHalf + 1));

/// A patch whose luminance standard deviation (of a 0..1 image) is below this
/// carries no usable texture.
constexpr double kMinStd = 0.006;

using Samples = std::array<double, kMaxSamples>;

/// Sample the patch of `view`. Returns false when any sample falls outside the
/// image or the point is not in front of the camera. `spacing` is the
/// world-space distance between neighbouring samples.
bool sample_patch(const RefineView& view, const Eigen::Vector3d& point, const Eigen::Vector3d& u,
                  const Eigen::Vector3d& w, double spacing, int half, Samples& out) {
    const int w_img = view.gray.width();
    const int h_img = view.gray.height();
    std::size_t k = 0;
    for (int j = -half; j <= half; ++j) {
        for (int i = -half; i <= half; ++i) {
            const Eigen::Vector3d p =
                point + spacing * (static_cast<double>(i) * u + static_cast<double>(j) * w);
            const Eigen::Vector3d cam = view.R * p + view.t;
            Eigen::Vector2d pixel;
            if (cam.z() <= 1e-9 || !view.calibration.try_project(cam, &pixel)) {
                return false;
            }
            // Pixel centres sit at +0.5: FloatImage::sample wants (0,0) = centre.
            const double sx = pixel.x() - 0.5;
            const double sy = pixel.y() - 0.5;
            if (sx < 0.0 || sy < 0.0 || sx > static_cast<double>(w_img - 1) ||
                sy > static_cast<double>(h_img - 1)) {
                return false;
            }
            out[k++] = static_cast<double>(
                view.gray.sample(static_cast<float>(sx), static_cast<float>(sy)));
        }
    }
    return true;
}

/// Subtract the mean in place and return the standard deviation.
double centre_samples(Samples& s, std::size_t n) {
    double mean = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        mean += s[i];
    }
    mean /= static_cast<double>(n);
    double var = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        s[i] -= mean;
        var += s[i] * s[i];
    }
    return std::sqrt(var / static_cast<double>(n));
}

}  // namespace

PatchCost evaluate_patch_cost(const std::vector<RefineView>& views, const std::vector<int>& selected,
                              const Eigen::Vector3d& point, const Eigen::Vector3d& u,
                              const Eigen::Vector3d& w, int half, int min_other_views) {
    PatchCost result;
    if (selected.size() < 2 || half < 1 || half > kMaxHalf) {
        return result;
    }
    const RefineView& ref = views[static_cast<std::size_t>(selected[0])];
    const double depth = (ref.R * point + ref.t).z();
    if (depth <= 1e-9 || ref.calibration.f <= 0.0) {
        return result;
    }
    // One reference-view pixel at the patch's depth.
    const double spacing = depth / ref.calibration.f;

    const std::size_t side = static_cast<std::size_t>(2 * half + 1);
    const std::size_t n = side * side;

    Samples ref_samples{};
    if (!sample_patch(ref, point, u, w, spacing, half, ref_samples)) {
        return result;
    }
    const double ref_std = centre_samples(ref_samples, n);
    if (ref_std < kMinStd) {
        return result;
    }

    double total = 0.0;
    int used = 0;
    Samples other{};
    for (std::size_t s = 1; s < selected.size(); ++s) {
        const RefineView& view = views[static_cast<std::size_t>(selected[s])];
        if (!sample_patch(view, point, u, w, spacing, half, other)) {
            continue;
        }
        const double other_std = centre_samples(other, n);
        if (other_std < kMinStd) {
            continue;
        }
        double dot = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            dot += ref_samples[i] * other[i];
        }
        const double zncc = dot / (static_cast<double>(n) * ref_std * other_std);
        total += std::clamp(1.0 - zncc, 0.0, 1.0);
        ++used;
    }
    if (used < std::max(1, min_other_views)) {
        return result;
    }
    result.cost = total / static_cast<double>(used);
    result.views_used = used;
    result.valid = true;
    return result;
}

}  // namespace alphashape
