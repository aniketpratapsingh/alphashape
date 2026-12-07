#include "apps/gui/viewer/cloud_tools.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "apps/gui/viewer/cloud_palette.hpp"
#include "apps/gui/viewer/region_gizmo.hpp"
#include "base/utils/error.hpp"
#include "common/commands/cloud_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "model/cloud/point_attributes.hpp"

namespace alphashape::gui {

// --- Display modes -------------------------------------------------------------------------

const std::vector<PointCloudRenderMode>& all_render_modes() {
    static const std::vector<PointCloudRenderMode> modes = {
        PointCloudRenderMode::Solid,      PointCloudRenderMode::Colors,
        PointCloudRenderMode::Classes,    PointCloudRenderMode::Confidence,
        PointCloudRenderMode::Elevation,  PointCloudRenderMode::Normal,
        PointCloudRenderMode::SelectionHighlight};
    return modes;
}

const char* render_mode_name(PointCloudRenderMode mode) {
    switch (mode) {
        case PointCloudRenderMode::Solid:
            return "Solid";
        case PointCloudRenderMode::Colors:
            return "Colors";
        case PointCloudRenderMode::Classes:
            return "Classes";
        case PointCloudRenderMode::Confidence:
            return "Confidence";
        case PointCloudRenderMode::Elevation:
            return "Elevation";
        case PointCloudRenderMode::Normal:
            return "Normal";
        case PointCloudRenderMode::SelectionHighlight:
            return "Selection";
    }
    return "Colors";
}

PointCloudRenderMode parse_render_mode(const std::string& name) {
    for (const PointCloudRenderMode mode : all_render_modes()) {
        if (name == render_mode_name(mode)) {
            return mode;
        }
    }
    return PointCloudRenderMode::Colors;
}

CloudColourScale colour_scale_for(const PointCloud& cloud) {
    CloudColourScale scale;
    if (!cloud.points.empty()) {
        double low = std::numeric_limits<double>::infinity();
        double high = -std::numeric_limits<double>::infinity();
        for (const Eigen::Vector3d& point : cloud.points) {
            low = std::min(low, point.z());
            high = std::max(high, point.z());
        }
        scale.z_min = static_cast<float>(low);
        scale.z_max = static_cast<float>(high);
    }
    if (!cloud.confidence.empty()) {
        const auto range = std::minmax_element(cloud.confidence.begin(), cloud.confidence.end());
        scale.confidence_min = *range.first;
        scale.confidence_max = *range.second;
    }
    return scale;
}

Eigen::Vector3f ramp_colour(float t) {
    static const Eigen::Vector3f stops[5] = {
        Eigen::Vector3f(0.10F, 0.12F, 0.45F), Eigen::Vector3f(0.13F, 0.40F, 0.62F),
        Eigen::Vector3f(0.15F, 0.62F, 0.50F), Eigen::Vector3f(0.55F, 0.80F, 0.25F),
        Eigen::Vector3f(0.98F, 0.90F, 0.15F)};
    const float clamped = std::min(std::max(std::isfinite(t) ? t : 0.0F, 0.0F), 1.0F);
    const float scaled = clamped * 4.0F;
    const int lower = std::min(static_cast<int>(scaled), 3);
    const float fraction = scaled - static_cast<float>(lower);
    return stops[lower] * (1.0F - fraction) + stops[lower + 1] * fraction;
}

namespace {

float normalised(float value, float low, float high) {
    const float span = high - low;
    return span > 0.0F ? (value - low) / span : 0.5F;
}

bool has_stored_colours(const PointCloud& cloud) {
    return cloud.colours.size() == cloud.points.size() * 3U;
}

Eigen::Vector3f stored_colour(const PointCloud& cloud, std::size_t index) {
    const std::size_t base = index * 3U;
    return Eigen::Vector3f(static_cast<float>(cloud.colours[base + 0]) / 255.0F,
                           static_cast<float>(cloud.colours[base + 1]) / 255.0F,
                           static_cast<float>(cloud.colours[base + 2]) / 255.0F);
}

}  // namespace

Eigen::Vector3f point_display_colour(const PointCloud& cloud, std::size_t index,
                                     PointCloudRenderMode mode, const CloudColourScale& scale,
                                     const CloudDisplayColours& colours) {
    switch (mode) {
        case PointCloudRenderMode::Solid:
            return colours.theme;
        case PointCloudRenderMode::Colors:
            return has_stored_colours(cloud) ? stored_colour(cloud, index) : colours.theme;
        case PointCloudRenderMode::Classes:
            if (cloud.classes.size() == cloud.points.size() && index < cloud.classes.size()) {
                return class_colour(cloud.classes[index]);
            }
            return colours.theme;
        case PointCloudRenderMode::Confidence:
            if (cloud.confidence.size() == cloud.points.size() && index < cloud.confidence.size()) {
                return ramp_colour(normalised(cloud.confidence[index], scale.confidence_min,
                                              scale.confidence_max));
            }
            return colours.theme;
        case PointCloudRenderMode::Elevation:
            if (index < cloud.points.size()) {
                return ramp_colour(normalised(static_cast<float>(cloud.points[index].z()),
                                              scale.z_min, scale.z_max));
            }
            return colours.theme;
        case PointCloudRenderMode::Normal:
            if (cloud.normals.size() == cloud.points.size() && index < cloud.normals.size()) {
                const Eigen::Vector3f& normal = cloud.normals[index];
                return (normal * 0.5F + Eigen::Vector3f::Constant(0.5F))
                    .cwiseMax(0.0F)
                    .cwiseMin(1.0F);
            }
            return colours.theme;
        case PointCloudRenderMode::SelectionHighlight:
            if (cloud.selected.size() == cloud.points.size() && index < cloud.selected.size() &&
                cloud.selected[index] != 0) {
                return colours.selection;
            }
            return has_stored_colours(cloud) ? stored_colour(cloud, index) : colours.theme;
    }
    return colours.theme;
}

// --- Classification brush -----------------------------------------------------------------

double world_radius_at(const Eigen::Matrix4d& view_projection, int width, int height,
                       const Eigen::Vector3d& at, double pixels) {
    if (width <= 0 || height <= 0 || !(pixels > 0.0)) {
        return 0.0;
    }
    // Where `at` lands on screen, then the points on the rays through that pixel and through a
    // pixel `pixels` to its right that are closest to `at`: their distance is the world length
    // of the offset at that depth, for a perspective and an orthographic view alike.
    const Eigen::Vector4d clip = view_projection * at.homogeneous();
    if (!(std::abs(clip.w()) > 1e-12)) {
        return 0.0;
    }
    const double px = (clip.x() / clip.w() + 1.0) * 0.5 * static_cast<double>(width);
    const double py = (1.0 - clip.y() / clip.w()) * 0.5 * static_cast<double>(height);
    const auto closest = [&](double x) {
        const GizmoRay ray = ray_from_screen(view_projection, width, height, Eigen::Vector2d(x, py));
        const double norm2 = ray.direction.squaredNorm();
        const double t = norm2 > 0.0 ? (at - ray.origin).dot(ray.direction) / norm2 : 0.0;
        return Eigen::Vector3d(ray.origin + ray.direction * t);
    };
    return (closest(px + pixels) - closest(px)).norm();
}

void ClassBrush::begin(const PointCloud& cloud, const BrushOptions& options) {
    options_ = options;
    if (options_.class_value >= kPointClassCount) {
        throw ValueError("ClassBrush: class " + std::to_string(options_.class_value) +
                         " is not one of the " + std::to_string(kPointClassCount) +
                         " point classes");
    }
    if (cloud.classes.empty()) {
        original_.assign(cloud.points.size(), class_index(PointClass::Unclassified));
    } else if (cloud.classes.size() == cloud.points.size()) {
        original_ = cloud.classes;
    } else {
        throw ValueError("ClassBrush: the cloud's classes do not match its points");
    }
    classes_ = original_;
    changed_ = 0;
    first_world_radius_ = 0.0;
    have_first_radius_ = false;
    active_ = true;
}

std::uint8_t ClassBrush::paint_value() const {
    return options_.erase ? class_index(PointClass::Unclassified) : options_.class_value;
}

double ClassBrush::radius_for(const Eigen::Matrix4d& view_projection, int width, int height,
                              const Eigen::Vector3d& hit) {
    if (options_.constant_size && have_first_radius_) {
        return first_world_radius_;
    }
    const double radius = world_radius_at(view_projection, width, height, hit, options_.radius_px);
    if (!have_first_radius_) {
        first_world_radius_ = radius;
        have_first_radius_ = true;
    }
    return radius;
}

std::size_t ClassBrush::dab(const PointCloud& cloud, const Eigen::Vector3d& hit,
                            double world_radius) {
    if (!active_) {
        throw ValueError("ClassBrush: no stroke is in progress");
    }
    if (cloud.points.size() != classes_.size()) {
        throw ValueError("ClassBrush: the cloud changed during the stroke");
    }
    if (!(world_radius > 0.0)) {
        return 0;
    }
    const double radius2 = world_radius * world_radius;
    const std::uint8_t value = paint_value();
    std::size_t changed = 0;
    for (std::size_t i = 0; i < cloud.points.size(); ++i) {
        if ((cloud.points[i] - hit).squaredNorm() <= radius2 && classes_[i] != value) {
            classes_[i] = value;
            ++changed;
        }
    }
    changed_ += changed;
    return changed;
}

std::unique_ptr<AbstractCommand> ClassBrush::end(std::int32_t chunk_id) {
    std::unique_ptr<AbstractCommand> command;
    if (active_ && classes_ != original_) {
        command = make_set_point_classes_command(chunk_id, std::move(classes_), "Paint Class");
    }
    cancel();
    return command;
}

void ClassBrush::cancel() {
    active_ = false;
    original_.clear();
    classes_.clear();
    changed_ = 0;
    have_first_radius_ = false;
    first_world_radius_ = 0.0;
}

// --- Screen-space selection ----------------------------------------------------------------

std::vector<Eigen::Vector2d> rect_polygon(const Eigen::Vector2d& a, const Eigen::Vector2d& b) {
    const double x0 = std::min(a.x(), b.x());
    const double x1 = std::max(a.x(), b.x());
    const double y0 = std::min(a.y(), b.y());
    const double y1 = std::max(a.y(), b.y());
    return {Eigen::Vector2d(x0, y0), Eigen::Vector2d(x1, y0), Eigen::Vector2d(x1, y1),
            Eigen::Vector2d(x0, y1)};
}

namespace {

bool inside_polygon(const std::vector<Eigen::Vector2d>& ring, double x, double y) {
    bool inside = false;
    for (std::size_t i = 0, j = ring.size() - 1; i < ring.size(); j = i++) {
        const Eigen::Vector2d& a = ring[i];
        const Eigen::Vector2d& b = ring[j];
        if ((a.y() > y) != (b.y() > y) &&
            x < (b.x() - a.x()) * (y - a.y()) / (b.y() - a.y()) + a.x()) {
            inside = !inside;
        }
    }
    return inside;
}

/// Pixel and NDC depth of `world`, or false when it is not in front of the camera.
bool project_to_pixel(const Eigen::Matrix4d& vp, int width, int height,
                      const Eigen::Vector3d& world, Eigen::Vector2d* pixel, double* depth) {
    const Eigen::Vector4d clip = vp * world.homogeneous();
    if (!(clip.w() > 1e-12)) {
        return false;
    }
    const double ndc_z = clip.z() / clip.w();
    if (ndc_z < -1.0 || ndc_z > 1.0) {
        return false;
    }
    *pixel = Eigen::Vector2d((clip.x() / clip.w() + 1.0) * 0.5 * static_cast<double>(width),
                             (1.0 - clip.y() / clip.w()) * 0.5 * static_cast<double>(height));
    *depth = ndc_z;
    return true;
}

}  // namespace

std::vector<std::uint8_t> select_in_screen_polygon(
    const std::vector<Eigen::Vector3d>& positions, const Eigen::Matrix4d& view_projection,
    int width, int height, const std::vector<Eigen::Vector2d>& polygon_px) {
    std::vector<std::uint8_t> hits(positions.size(), 0);
    if (polygon_px.size() < 3 || width <= 0 || height <= 0) {
        return hits;
    }
    for (std::size_t i = 0; i < positions.size(); ++i) {
        Eigen::Vector2d pixel;
        double depth = 0.0;
        if (project_to_pixel(view_projection, width, height, positions[i], &pixel, &depth) &&
            inside_polygon(polygon_px, pixel.x(), pixel.y())) {
            hits[i] = 1;
        }
    }
    return hits;
}

bool pick_nearest_to_pixel(const std::vector<Eigen::Vector3d>& positions,
                           const Eigen::Matrix4d& view_projection, int width, int height,
                           const Eigen::Vector2d& pixel, double tolerance_px, PickedPoint* out) {
    double best_depth = std::numeric_limits<double>::infinity();
    bool found = false;
    for (std::size_t i = 0; i < positions.size(); ++i) {
        Eigen::Vector2d projected;
        double depth = 0.0;
        if (!project_to_pixel(view_projection, width, height, positions[i], &projected, &depth)) {
            continue;
        }
        if ((projected - pixel).norm() <= tolerance_px && depth < best_depth) {
            best_depth = depth;
            found = true;
            if (out != nullptr) {
                out->index = i;
                out->position = positions[i];
            }
        }
    }
    return found;
}

std::vector<std::uint8_t> combine_flags(const std::vector<std::uint8_t>& current,
                                        const std::vector<std::uint8_t>& hits,
                                        cloud::SelectCombine mode) {
    std::vector<std::uint8_t> result(hits.size(), 0);
    const bool have_current = current.size() == hits.size();
    for (std::size_t i = 0; i < hits.size(); ++i) {
        const bool was = have_current && current[i] != 0;
        const bool hit = hits[i] != 0;
        bool now = false;
        switch (mode) {
            case cloud::SelectCombine::Replace:
                now = hit;
                break;
            case cloud::SelectCombine::Add:
                now = was || hit;
                break;
            case cloud::SelectCombine::Subtract:
                now = was && !hit;
                break;
            case cloud::SelectCombine::Intersect:
                now = was && hit;
                break;
        }
        result[i] = now ? 1 : 0;
    }
    return result;
}

const Chunk* active_chunk_of_document(const Document& document) {
    const std::int32_t id = document.active_chunk_id();
    if (id < 0) {
        return nullptr;
    }
    for (const std::shared_ptr<Chunk>& chunk : document.workspace().chunks()) {
        if (chunk != nullptr && chunk->id() == id) {
            return chunk.get();
        }
    }
    return nullptr;
}

// --- Count line ----------------------------------------------------------------------------

std::string selection_count_line(std::size_t points, std::size_t selected) {
    if (points == 0) {
        return "No points";
    }
    std::string digits = std::to_string(points);
    std::string grouped;
    for (std::size_t i = 0; i < digits.size(); ++i) {
        if (i > 0 && (digits.size() - i) % 3 == 0) {
            grouped += ' ';
        }
        grouped += digits[i];
    }
    const double percent =
        100.0 * static_cast<double>(std::min(selected, points)) / static_cast<double>(points);
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.1f", percent);
    // U+00B7 MIDDLE DOT as UTF-8.
    return grouped + " points \xC2\xB7 " + buffer + "% selected";
}

}  // namespace alphashape::gui
