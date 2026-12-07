#include "common/algorithm/point_cloud/colorize.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <limits>
#include <string>

#include "base/utils/error.hpp"
#include "base/utils/omp.hpp"

namespace alphashape::cloud {
namespace {

constexpr int kMaxViews = 8;

/// The best few (score, colour) candidates of one point.
struct Slots {
    float score[kMaxViews] = {};
    float rgb[kMaxViews][3] = {};
};

void validate(const ColorizeOptions& options) {
    if (options.downscale < 1) {
        throw ValueError("colorize: downscale must be at least 1");
    }
    if (options.max_views < 1 || options.max_views > kMaxViews) {
        throw ValueError("colorize: max_views must be within 1..8");
    }
    if (!(options.occlusion_tolerance >= 0.0) || !(options.border_fraction >= 0.0) ||
        !(options.min_cosine >= 0.0)) {
        throw ValueError("colorize: tolerances must not be negative");
    }
}

void report(const ColorizeOptions& options, double fraction) {
    if (options.on_progress) {
        options.on_progress(std::clamp(fraction, 0.0, 1.0));
    }
}

/// Bilinear sample of an 8-bit image at continuous coordinates (pixel centres at
/// integers), edges clamped. Grey images replicate their channel.
void sample_image(const Image& image, double x, double y, float out[3]) {
    const int w = image.width();
    const int h = image.height();
    x = std::clamp(x, 0.0, static_cast<double>(w - 1));
    y = std::clamp(y, 0.0, static_cast<double>(h - 1));
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = std::min(x0 + 1, w - 1);
    const int y1 = std::min(y0 + 1, h - 1);
    const float fx = static_cast<float>(x - static_cast<double>(x0));
    const float fy = static_cast<float>(y - static_cast<double>(y0));
    const int channels = image.channels();
    for (int c = 0; c < 3; ++c) {
        const int ch = channels >= 3 ? c : 0;
        const float top = static_cast<float>(image.at(x0, y0, ch)) * (1.0F - fx) +
                          static_cast<float>(image.at(x1, y0, ch)) * fx;
        const float bottom = static_cast<float>(image.at(x0, y1, ch)) * (1.0F - fx) +
                             static_cast<float>(image.at(x1, y1, ch)) * fx;
        out[c] = top * (1.0F - fy) + bottom * fy;
    }
}

std::uint8_t to_byte(double value) {
    return static_cast<std::uint8_t>(std::clamp(std::lround(value), 0L, 255L));
}

/// Pixel-space projection of a camera-frame point; false when it does not project.
bool project(const Calibration& calibration, const Eigen::Vector3d& p_cam, Eigen::Vector2d* pixel) {
    if (calibration.type == CameraType::Frame && !(p_cam.z() > 0.0)) {
        return false;
    }
    return calibration.try_project(p_cam, pixel);
}

}  // namespace

ColorizeResult colorize_from_views(const PointCloud& cloud, const std::vector<ColorView>& views,
                                   const ViewImageProvider& images,
                                   const ColorizeOptions& options) {
    validate(options);
    const std::size_t n = cloud.points.size();
    ColorizeResult result;
    result.colours.assign(n * 3, 0);
    result.covered.assign(n, 0);
    report(options, 0.0);
    if (n == 0 || views.empty()) {
        report(options, 1.0);
        return result;
    }
    const bool has_normals = cloud.normals.size() == n;
    const std::size_t keep = static_cast<std::size_t>(options.max_views);
    std::vector<Slots> slots(n);
    const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(n);
    const float inf = std::numeric_limits<float>::infinity();
    const double occlusion_ratio = 1.0 / (1.0 - std::min(options.occlusion_tolerance, 0.9));

    for (std::size_t v = 0; v < views.size(); ++v) {
        if (options.cancelled && options.cancelled()) {
            throw Error("colorize: cancelled");
        }
        const ColorView& view = views[v];
        const Calibration& cal = view.calibration;
        if (cal.width <= 0 || cal.height <= 0) {
            throw ValueError("colorize: a view has an empty calibration");
        }
        std::vector<std::uint8_t> excluded;
        if (options.excluded) {
            excluded = options.excluded(v);
            if (!excluded.empty() &&
                excluded.size() != static_cast<std::size_t>(cal.width) *
                                       static_cast<std::size_t>(cal.height)) {
                throw ValueError("colorize: a view's exclusion flags have the wrong size");
            }
        }
        const Image image = images(v);
        if (image.empty()) {
            throw ValueError("colorize: a view has no image");
        }
        const double sx = static_cast<double>(image.width()) / static_cast<double>(cal.width);
        const double sy = static_cast<double>(image.height()) / static_cast<double>(cal.height);
        const Eigen::Vector3d centre = -view.R.transpose() * view.t;
        const int cell = options.downscale;
        const int gw = (cal.width + cell - 1) / cell;
        const int gh = (cal.height + cell - 1) / cell;

        // Distance and pixel of every point (infinite distance = not in this view).
        std::vector<Eigen::Vector2f> pixel(n, Eigen::Vector2f(-1.0F, -1.0F));
        std::vector<float> distance(n, inf);
#pragma omp parallel for schedule(static)
        for (std::ptrdiff_t i = 0; i < count; ++i) {
            const std::size_t row = static_cast<std::size_t>(i);
            const Eigen::Vector3d p_cam = view.R * cloud.points[row] + view.t;
            Eigen::Vector2d px;
            if (!project(cal, p_cam, &px)) {
                continue;
            }
            if (!(px.x() >= 0.0 && px.y() >= 0.0 && px.x() < static_cast<double>(cal.width) &&
                  px.y() < static_cast<double>(cal.height))) {
                continue;
            }
            pixel[row] = px.cast<float>();
            distance[row] = static_cast<float>(p_cam.norm());
        }

        // Nearest distance per cell, then widened by a 3 x 3 minimum.
        const std::size_t cells = static_cast<std::size_t>(gw) * static_cast<std::size_t>(gh);
        std::vector<float> near_depth(cells, inf);
        for (std::size_t i = 0; i < n; ++i) {
            if (distance[i] == inf) {
                continue;
            }
            const int cx = std::min(gw - 1, static_cast<int>(pixel[i].x()) / cell);
            const int cy = std::min(gh - 1, static_cast<int>(pixel[i].y()) / cell);
            float& slot = near_depth[static_cast<std::size_t>(cy) * static_cast<std::size_t>(gw) +
                                     static_cast<std::size_t>(cx)];
            slot = std::min(slot, distance[i]);
        }
        std::vector<float> widened(cells, inf);
        for (int y = 0; y < gh; ++y) {
            for (int x = 0; x < gw; ++x) {
                float best = inf;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int xx = x + dx;
                        const int yy = y + dy;
                        if (xx < 0 || yy < 0 || xx >= gw || yy >= gh) {
                            continue;
                        }
                        best = std::min(best, near_depth[static_cast<std::size_t>(yy) *
                                                             static_cast<std::size_t>(gw) +
                                                         static_cast<std::size_t>(xx)]);
                    }
                }
                widened[static_cast<std::size_t>(y) * static_cast<std::size_t>(gw) +
                        static_cast<std::size_t>(x)] = best;
            }
        }

        const double margin =
            std::max(1.0, options.border_fraction *
                              static_cast<double>(std::min(cal.width, cal.height)));
#pragma omp parallel for schedule(static)
        for (std::ptrdiff_t i = 0; i < count; ++i) {
            const std::size_t row = static_cast<std::size_t>(i);
            if (distance[row] == inf) {
                continue;
            }
            const double u = static_cast<double>(pixel[row].x());
            const double w = static_cast<double>(pixel[row].y());
            const int cx = std::min(gw - 1, static_cast<int>(u) / cell);
            const int cy = std::min(gh - 1, static_cast<int>(w) / cell);
            const float nearest = widened[static_cast<std::size_t>(cy) *
                                              static_cast<std::size_t>(gw) +
                                          static_cast<std::size_t>(cx)];
            if (static_cast<double>(distance[row]) > static_cast<double>(nearest) * occlusion_ratio) {
                continue;  // a nearer surface hides this point
            }
            if (!excluded.empty() &&
                excluded[static_cast<std::size_t>(w) * static_cast<std::size_t>(cal.width) +
                         static_cast<std::size_t>(u)] != 0) {
                continue;  // a masked pixel supplies no colour
            }
            double cosine = 1.0;
            if (has_normals) {
                const Eigen::Vector3d to_camera = centre - cloud.points[row];
                const double length = to_camera.norm();
                if (length <= 0.0) {
                    continue;
                }
                cosine = cloud.normals[row].cast<double>().dot(to_camera) / length;
                if (cosine < options.min_cosine) {
                    continue;
                }
            }
            const double border = std::min(std::min(u, w), std::min(static_cast<double>(cal.width) - u,
                                                                     static_cast<double>(cal.height) - w));
            const double taper = std::min(1.0, border / margin);
            const float score = static_cast<float>(cosine * taper);
            if (!(score > 1e-4F)) {
                continue;
            }
            Slots& slot = slots[row];
            std::size_t worst = 0;
            for (std::size_t k = 1; k < keep; ++k) {
                if (slot.score[k] < slot.score[worst]) {
                    worst = k;
                }
            }
            if (score <= slot.score[worst]) {
                continue;
            }
            float rgb[3];
            sample_image(image, u * sx - 0.5, w * sy - 0.5, rgb);
            slot.score[worst] = score;
            for (int c = 0; c < 3; ++c) {
                slot.rgb[worst][c] = rgb[c];
            }
        }
        report(options, static_cast<double>(v + 1) / static_cast<double>(views.size()));
    }

    for (std::size_t i = 0; i < n; ++i) {
        double total = 0.0;
        double sum[3] = {0.0, 0.0, 0.0};
        for (std::size_t k = 0; k < keep; ++k) {
            const double s = static_cast<double>(slots[i].score[k]);
            if (s > 0.0) {
                total += s;
                for (int c = 0; c < 3; ++c) {
                    sum[c] += s * static_cast<double>(slots[i].rgb[k][c]);
                }
            }
        }
        if (total > 0.0) {
            result.covered[i] = 1;
            for (std::size_t c = 0; c < 3; ++c) {
                result.colours[i * 3 + c] = to_byte(sum[c] / total);
            }
        }
    }
    report(options, 1.0);
    return result;
}

ColorizeResult colorize_from_raster(const PointCloud& cloud, const GeoRaster<std::uint8_t>& raster,
                                    const ColorizeOptions& options) {
    validate(options);
    const std::size_t n = cloud.points.size();
    ColorizeResult result;
    result.colours.assign(n * 3, 0);
    result.covered.assign(n, 0);
    report(options, 0.0);
    const int channels = raster.channels;
    const bool usable =
        raster.grid.width > 0 && raster.grid.height > 0 &&
        (channels == 1 || channels == 3 || channels == 4) &&
        raster.data.size() == static_cast<std::size_t>(raster.grid.width) *
                                  static_cast<std::size_t>(raster.grid.height) *
                                  static_cast<std::size_t>(channels);
    if (n == 0 || !usable) {
        report(options, 1.0);
        return result;
    }
    const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(n);
#pragma omp parallel for schedule(static)
    for (std::ptrdiff_t i = 0; i < count; ++i) {
        const std::size_t row = static_cast<std::size_t>(i);
        const Eigen::Vector2d p =
            raster.grid.to_pixel(cloud.points[row].x(), cloud.points[row].y());
        const int pc = static_cast<int>(std::floor(p.x()));
        const int pr = static_cast<int>(std::floor(p.y()));
        if (!raster.grid.contains_pixel(pc, pr)) {
            continue;
        }
        if (channels == 4 && raster.at(pc, pr, 3) == 0) {
            continue;
        }
        // Bilinear over the four pixel centres around the point, skipping nodata.
        const double gx = p.x() - 0.5;
        const double gy = p.y() - 0.5;
        const int x0 = static_cast<int>(std::floor(gx));
        const int y0 = static_cast<int>(std::floor(gy));
        const double fx = gx - static_cast<double>(x0);
        const double fy = gy - static_cast<double>(y0);
        double total = 0.0;
        double sum[3] = {0.0, 0.0, 0.0};
        for (int dy = 0; dy <= 1; ++dy) {
            for (int dx = 0; dx <= 1; ++dx) {
                const int xx = x0 + dx;
                const int yy = y0 + dy;
                if (!raster.grid.contains_pixel(xx, yy)) {
                    continue;
                }
                if (channels == 4 && raster.at(xx, yy, 3) == 0) {
                    continue;
                }
                const double weight = (dx == 0 ? 1.0 - fx : fx) * (dy == 0 ? 1.0 - fy : fy);
                total += weight;
                for (int c = 0; c < 3; ++c) {
                    sum[c] += weight *
                              static_cast<double>(raster.at(xx, yy, channels == 1 ? 0 : c));
                }
            }
        }
        for (int c = 0; c < 3; ++c) {
            const std::size_t out = row * 3 + static_cast<std::size_t>(c);
            if (total > 0.0) {
                result.colours[out] = to_byte(sum[c] / total);
            } else {
                // Only zero-weight neighbours: take the containing pixel as is.
                result.colours[out] = raster.at(pc, pr, channels == 1 ? 0 : c);
            }
        }
        result.covered[row] = 1;
    }
    report(options, 1.0);
    return result;
}

}  // namespace alphashape::cloud
