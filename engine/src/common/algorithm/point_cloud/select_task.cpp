#include "common/algorithm/point_cloud/select_task.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/elevation/surface_frame.hpp"
#include "common/algorithm/point_cloud/point_classification.hpp"
#include "common/algorithm/point_cloud/sampling.hpp"
#include "common/commands/cloud_commands.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/mask.hpp"
#include "common/io/camera_image.hpp"
#include "model/camera/calibration.hpp"
#include "model/cloud/point_attributes.hpp"

namespace alphashape {
namespace {

constexpr double kUnbounded = 1e18;

/// The active chunk, which must hold a point cloud.
Chunk& cloud_chunk(Document& document, const std::string& task) {
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error(task + " needs an active chunk");
    }
    if (chunk->point_cloud().points.empty()) {
        throw ValueError(task + ": the chunk has no point cloud; run BuildPointCloud first");
    }
    return *chunk;
}

void declare_combine(Params& params) {
    ParamSpec combine{"combine", ParamType::String, std::string("replace"),
                      "How the hits join the current selection: replace, add, subtract or "
                      "intersect."};
    combine.choices = {"replace", "add", "subtract", "intersect"};
    params.declare(combine);
}

void declare_mode(Params& params) {
    ParamSpec mode{"mode", ParamType::String, std::string("inside"),
                   "Select the points inside or outside the region."};
    mode.choices = {"inside", "outside"};
    params.declare(mode);
}

bool parse_inside(const std::string& mode, const std::string& task) {
    if (mode == "inside") {
        return true;
    }
    if (mode == "outside") {
        return false;
    }
    throw ValueError(task + ": mode must be 'inside' or 'outside'");
}

/// Folds `hits` into the chunk's selection and installs it as one undoable command.
void apply_hits(Document& document, Chunk& chunk, const std::vector<std::uint8_t>& hits,
                const std::string& combine, const std::string& label,
                const std::string& task) {
    const cloud::SelectCombine mode = cloud::parse_select_combine(combine);
    std::vector<std::uint8_t> selection = cloud::combine_selection(chunk.point_cloud(), hits, mode);
    const std::size_t selected = [&] {
        std::size_t n = 0;
        for (const std::uint8_t f : selection) {
            n += f != 0 ? 1U : 0U;
        }
        return n;
    }();
    make_set_point_selection_command(chunk.id(), std::move(selection), label)->apply(document);
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << task << ": " << selected << " of "
                            << document.active_chunk()->point_cloud().points.size()
                            << " points selected";
    }
}

int hex_digit(char c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return 10 + (c - 'a');
    }
    if (c >= 'A' && c <= 'F') {
        return 10 + (c - 'A');
    }
    return -1;
}

/// "#rrggbb" (the hash is optional) to three bytes.
void parse_colour(const std::string& text, std::uint8_t rgb[3]) {
    const std::size_t start = !text.empty() && text[0] == '#' ? 1 : 0;
    if (text.size() != start + 6) {
        throw ValueError("SelectPointsByColor: colour must look like \"#rrggbb\"");
    }
    for (std::size_t c = 0; c < 3; ++c) {
        const int hi = hex_digit(text[start + 2 * c]);
        const int lo = hex_digit(text[start + 2 * c + 1]);
        if (hi < 0 || lo < 0) {
            throw ValueError("SelectPointsByColor: colour must look like \"#rrggbb\"");
        }
        rgb[c] = static_cast<std::uint8_t>(hi * 16 + lo);
    }
}

bool parse_altitude(const Shape& shape, const char* key, double& out) {
    const auto it = shape.attributes.find(key);
    if (it == shape.attributes.end()) {
        return false;
    }
    try {
        std::size_t used = 0;
        const double value = std::stod(it->second, &used);
        if (used == it->second.size() && std::isfinite(value)) {
            out = value;
            return true;
        }
    } catch (const std::exception&) {
        // fall through to the error below
    }
    throw ValueError("shape '" + shape.label + "': attribute " + key + " is not a number");
}

}  // namespace

std::vector<std::uint8_t> select_points_by_mask(const Chunk& chunk, bool require_all) {
    const PointCloud& cloud = chunk.point_cloud();
    const std::size_t n = cloud.points.size();
    std::vector<std::uint16_t> seen(n, 0);
    std::vector<std::uint16_t> masked(n, 0);
    for (const Camera& camera : chunk.cameras()) {
        if (!camera.enabled) {
            continue;
        }
        const Mask* mask = chunk.find_mask(camera.id);
        if (mask == nullptr || !mask->is_valid()) {
            continue;
        }
        const Sensor* sensor = find_effective_sensor(chunk, camera);
        if (sensor == nullptr) {
            continue;
        }
        const Calibration calibration = sensor_pipeline_calibration(*sensor);
        if (calibration.width <= 0 || calibration.height <= 0) {
            continue;
        }
        const Eigen::Matrix3d rotation = camera.pose.block<3, 3>(0, 0);
        const Eigen::Vector3d translation = camera.pose.block<3, 1>(0, 3);
        const double sx = static_cast<double>(mask->width) / static_cast<double>(calibration.width);
        const double sy =
            static_cast<double>(mask->height) / static_cast<double>(calibration.height);
        for (std::size_t i = 0; i < n; ++i) {
            const Eigen::Vector3d p_cam = rotation * cloud.points[i] + translation;
            if (calibration.type == CameraType::Frame && !(p_cam.z() > 0.0)) {
                continue;
            }
            Eigen::Vector2d pixel;
            if (!calibration.try_project(p_cam, &pixel)) {
                continue;
            }
            if (!(pixel.x() >= 0.0 && pixel.y() >= 0.0 &&
                  pixel.x() < static_cast<double>(calibration.width) &&
                  pixel.y() < static_cast<double>(calibration.height))) {
                continue;
            }
            const int mx = std::min(mask->width - 1, static_cast<int>(std::floor(pixel.x() * sx)));
            const int my =
                std::min(mask->height - 1, static_cast<int>(std::floor(pixel.y() * sy)));
            ++seen[i];
            if (!mask->uses_pixel(mx, my)) {
                ++masked[i];
            }
        }
    }
    std::vector<std::uint8_t> hits(n, 0);
    for (std::size_t i = 0; i < n; ++i) {
        const bool hit = require_all ? (seen[i] > 0 && masked[i] == seen[i]) : masked[i] > 0;
        hits[i] = hit ? 1 : 0;
    }
    return hits;
}

std::vector<ShapeRegion> shape_regions(const Chunk& chunk, const std::string& layer) {
    std::vector<ShapeRegion> regions;
    for (const Shape& shape : chunk.shapes().features) {
        if (shape.layer != layer) {
            continue;
        }
        const bool ring_like = shape.type == ShapeType::Polygon ||
                               (shape.type == ShapeType::Polyline && shape.closed);
        if (!ring_like || shape.vertices.size() < 3) {
            continue;
        }
        ShapeRegion item;
        const auto epsg = shape.attributes.find("EPSG");
        if (epsg != shape.attributes.end()) {
            try {
                std::size_t used = 0;
                item.epsg = std::stoi(epsg->second, &used);
                if (used != epsg->second.size() || item.epsg <= 0) {
                    item.epsg = -1;
                }
            } catch (const std::exception&) {
                item.epsg = -1;
            }
            if (item.epsg < 0) {
                throw ValueError("shape '" + shape.label + "': EPSG is not a positive code");
            }
        }
        item.region.ring.reserve(shape.vertices.size());
        for (const Eigen::Vector3d& v : shape.vertices) {
            item.region.ring.emplace_back(v.x(), v.y());
        }
        parse_altitude(shape, "min_altitude", item.region.z_min);
        parse_altitude(shape, "max_altitude", item.region.z_max);
        regions.push_back(std::move(item));
    }
    return regions;
}

std::vector<std::uint8_t> select_points_by_shapes(const Chunk& chunk, const std::string& layer,
                                                  bool inside) {
    const PointCloud& cloud = chunk.point_cloud();
    const std::vector<ShapeRegion> regions = shape_regions(chunk, layer);
    std::vector<std::uint8_t> in_any(cloud.points.size(), 0);
    std::vector<int> codes;
    for (const ShapeRegion& item : regions) {
        if (std::find(codes.begin(), codes.end(), item.epsg) == codes.end()) {
            codes.push_back(item.epsg);
        }
    }
    for (const int code : codes) {
        std::vector<cloud::PolygonRegion> group;
        for (const ShapeRegion& item : regions) {
            if (item.epsg == code) {
                group.push_back(item.region);
            }
        }
        std::vector<std::uint8_t> hits;
        if (code == 0) {
            hits = cloud::select_in_polygons(cloud, group, true);
        } else {
            // Throws ValueError on an unreferenced chunk.
            const elevation::SurfaceFrame frame = elevation::SurfaceFrame::for_chunk(chunk, code);
            PointCloud converted;
            converted.points.reserve(cloud.points.size());
            for (const Eigen::Vector3d& p : cloud.points) {
                converted.points.push_back(frame.to_plane(p));
            }
            hits = cloud::select_in_polygons(converted, group, true);
        }
        for (std::size_t i = 0; i < hits.size(); ++i) {
            in_any[i] = (in_any[i] != 0 || hits[i] != 0) ? 1 : 0;
        }
    }
    if (!inside) {
        for (std::uint8_t& flag : in_any) {
            flag = flag != 0 ? 0 : 1;
        }
    }
    return in_any;
}

std::unique_ptr<AbstractCommand> make_crop_selected_points_command(const Chunk& chunk) {
    const PointCloud& cloud = chunk.point_cloud();
    if (cloud.points.empty()) {
        throw ValueError("CropSelectedPoints: the chunk has no point cloud");
    }
    const std::vector<std::size_t> keep = cloud::indices_by_selection(cloud, true);
    if (keep.empty()) {
        throw ValueError("CropSelectedPoints: no points are selected");
    }
    return make_set_point_cloud_command(chunk.id(), cloud::subset(cloud, keep),
                                        "Crop Selected Points");
}

std::unique_ptr<AbstractCommand> make_remove_selected_points_command(const Chunk& chunk) {
    const PointCloud& cloud = chunk.point_cloud();
    if (cloud.points.empty()) {
        throw ValueError("RemoveSelectedPoints: the chunk has no point cloud");
    }
    const std::vector<std::size_t> keep = cloud::indices_by_selection(cloud, false);
    if (keep.size() == cloud.points.size()) {
        return nullptr;  // nothing selected
    }
    if (keep.empty()) {
        throw ValueError("RemoveSelectedPoints: every point is selected; removing them would "
                         "leave an empty cloud");
    }
    PointCloud rest = cloud::subset(cloud, keep);
    rest.selected.clear();
    return make_set_point_cloud_command(chunk.id(), std::move(rest), "Remove Selected Points");
}

std::unique_ptr<AbstractCommand> make_assign_class_command(const Chunk& chunk,
                                                           std::uint8_t class_value) {
    const PointCloud& cloud = chunk.point_cloud();
    if (cloud.points.empty()) {
        throw ValueError("AssignClass: the chunk has no point cloud");
    }
    // assign_class reads only the point count, the selection and the classes, so a
    // light stand-in avoids copying the whole cloud.
    PointCloud scratch;
    scratch.points.resize(cloud.points.size());
    scratch.classes = cloud.classes;
    point_classification::Selection selection;
    if (cloud::count_selected(cloud) > 0) {
        selection = cloud.selected;
    }
    point_classification::assign_class(scratch, selection, class_value);
    return make_set_point_classes_command(chunk.id(), std::move(scratch.classes), "Assign Class");
}

std::vector<Stage> PointCloudEditTask::stages() const {
    return {Stage{"select", 0}};
}

// --- SelectPointsByMask -----------------------------------------------------

void SelectPointsByMaskTask::declare_params(Params& params) const {
    ParamSpec require{"require", ParamType::String, std::string("any"),
                      "A point is selected when it lands on a masked-out pixel in any camera "
                      "that sees it (any), or in every camera that sees it (all)."};
    require.choices = {"any", "all"};
    params.declare(require);
    declare_combine(params);
}

void SelectPointsByMaskTask::apply(Document& document, Params& params, const Progress& progress) {
    const std::string require = params.get_string("require");
    if (require != "any" && require != "all") {
        throw ValueError("SelectPointsByMask: require must be 'any' or 'all'");
    }
    Chunk& chunk = cloud_chunk(document, "SelectPointsByMask");
    progress.update("select", 0.0);
    const std::vector<std::uint8_t> hits = select_points_by_mask(chunk, require == "all");
    apply_hits(document, chunk, hits, params.get_string("combine"), "Select Masked Points",
               "SelectPointsByMask");
    progress.update("select", 1.0);
}

// --- SelectPointsByColor ----------------------------------------------------

void SelectPointsByColorTask::declare_params(Params& params) const {
    params.declare({"colour", ParamType::String, std::string(),
                    "Target colour as \"#rrggbb\" (required)."});
    ParamSpec tolerance{"tolerance", ParamType::Int, std::int64_t{0},
                        "Largest allowed difference on each colour channel (0 = exact match)."};
    tolerance.minimum = std::int64_t{0};
    tolerance.maximum = std::int64_t{255};
    params.declare(tolerance);
    declare_combine(params);
}

void SelectPointsByColorTask::apply(Document& document, Params& params,
                                    const Progress& progress) {
    std::uint8_t rgb[3] = {0, 0, 0};
    parse_colour(params.get_string("colour"), rgb);
    const std::int64_t tolerance = params.get_int("tolerance");
    if (tolerance < 0 || tolerance > 255) {
        throw ValueError("SelectPointsByColor: tolerance must be within 0..255");
    }
    Chunk& chunk = cloud_chunk(document, "SelectPointsByColor");
    progress.update("select", 0.0);
    const std::vector<std::uint8_t> hits = cloud::select_by_colour(
        chunk.point_cloud(), rgb[0], rgb[1], rgb[2], static_cast<int>(tolerance));
    apply_hits(document, chunk, hits, params.get_string("combine"), "Select Points by Colour",
               "SelectPointsByColor");
    progress.update("select", 1.0);
}

// --- SelectPointsByShapes ---------------------------------------------------

void SelectPointsByShapesTask::declare_params(Params& params) const {
    params.declare({"shapes_layer", ParamType::String, std::string("Default"),
                    "Layer whose polygons define the region. A polygon may carry min_altitude "
                    "and max_altitude attributes (chunk-frame Z) bounding its volume."});
    declare_mode(params);
    declare_combine(params);
}

void SelectPointsByShapesTask::apply(Document& document, Params& params,
                                     const Progress& progress) {
    const bool inside = parse_inside(params.get_string("mode"), "SelectPointsByShapes");
    const std::string layer = params.get_string("shapes_layer");
    Chunk& chunk = cloud_chunk(document, "SelectPointsByShapes");
    progress.update("select", 0.0);
    if (shape_regions(chunk, layer).empty() && Log::enabled(LogLevel::Warn)) {
        log(LogLevel::Warn) << "SelectPointsByShapes: layer '" << layer << "' holds no polygon";
    }
    const std::vector<std::uint8_t> hits = select_points_by_shapes(chunk, layer, inside);
    apply_hits(document, chunk, hits, params.get_string("combine"), "Select Points by Shapes",
               "SelectPointsByShapes");
    progress.update("select", 1.0);
}

// --- SelectPointsByHeight ---------------------------------------------------

void SelectPointsByHeightTask::declare_params(Params& params) const {
    params.declare({"min", ParamType::Float, -kUnbounded,
                    "Lowest chunk-frame Z to select (inclusive); the default is unbounded."});
    params.declare({"max", ParamType::Float, kUnbounded,
                    "Highest chunk-frame Z to select (inclusive); the default is unbounded."});
    declare_combine(params);
}

void SelectPointsByHeightTask::apply(Document& document, Params& params,
                                     const Progress& progress) {
    const double low = params.get_float("min");
    const double high = params.get_float("max");
    if (!std::isfinite(low) || !std::isfinite(high) || low > high) {
        throw ValueError("SelectPointsByHeight: need finite min <= max");
    }
    Chunk& chunk = cloud_chunk(document, "SelectPointsByHeight");
    progress.update("select", 0.0);
    const std::vector<std::uint8_t> hits = cloud::select_by_height(chunk.point_cloud(), low, high);
    apply_hits(document, chunk, hits, params.get_string("combine"), "Select Points by Height",
               "SelectPointsByHeight");
    progress.update("select", 1.0);
}

// --- SelectPointsByRegion ---------------------------------------------------

void SelectPointsByRegionTask::declare_params(Params& params) const {
    declare_mode(params);
    declare_combine(params);
}

void SelectPointsByRegionTask::apply(Document& document, Params& params,
                                     const Progress& progress) {
    const bool inside = parse_inside(params.get_string("mode"), "SelectPointsByRegion");
    Chunk& chunk = cloud_chunk(document, "SelectPointsByRegion");
    progress.update("select", 0.0);
    const Region& region = chunk.region();
    const std::vector<std::uint8_t> hits = cloud::select_in_box(
        chunk.point_cloud(), region.centre, region.size, region.rotation, inside);
    apply_hits(document, chunk, hits, params.get_string("combine"), "Select Points by Region",
               "SelectPointsByRegion");
    progress.update("select", 1.0);
}

// --- InvertSelection --------------------------------------------------------

void InvertSelectionTask::declare_params(Params& /*params*/) const {}

void InvertSelectionTask::apply(Document& document, Params& /*params*/,
                                const Progress& progress) {
    Chunk& chunk = cloud_chunk(document, "InvertSelection");
    progress.update("select", 0.0);
    make_set_point_selection_command(chunk.id(), cloud::invert_selection(chunk.point_cloud()),
                                     "Invert Selection")
        ->apply(document);
    progress.update("select", 1.0);
}

// --- CropSelectedPoints / RemoveSelectedPoints ------------------------------

void CropSelectedPointsTask::declare_params(Params& /*params*/) const {}

void CropSelectedPointsTask::apply(Document& document, Params& /*params*/,
                                   const Progress& progress) {
    Chunk& chunk = cloud_chunk(document, "CropSelectedPoints");
    progress.update("select", 0.0);
    make_crop_selected_points_command(chunk)->apply(document);
    progress.update("select", 1.0);
}

void RemoveSelectedPointsTask::declare_params(Params& /*params*/) const {}

void RemoveSelectedPointsTask::apply(Document& document, Params& /*params*/,
                                     const Progress& progress) {
    Chunk& chunk = cloud_chunk(document, "RemoveSelectedPoints");
    progress.update("select", 0.0);
    const std::unique_ptr<AbstractCommand> command = make_remove_selected_points_command(chunk);
    if (command != nullptr) {
        command->apply(document);
    }
    progress.update("select", 1.0);
}

// --- AssignClass ------------------------------------------------------------

void AssignClassTask::declare_params(Params& params) const {
    ParamSpec value{"class_value", ParamType::Int, std::int64_t{1},
                    "Class index to assign (0 resets the classification, 1 = unclassified, "
                    "2 = ground, ...). Applies to the selected points, or to every point when "
                    "none is selected."};
    value.minimum = std::int64_t{0};
    value.maximum = static_cast<std::int64_t>(kPointClassCount) - 1;
    params.declare(value);
}

void AssignClassTask::apply(Document& document, Params& params, const Progress& progress) {
    const std::int64_t value = params.get_int("class_value");
    if (value < 0 || value >= static_cast<std::int64_t>(kPointClassCount)) {
        throw ValueError("AssignClass: class_value must be within 0.." +
                         std::to_string(kPointClassCount - 1));
    }
    Chunk& chunk = cloud_chunk(document, "AssignClass");
    progress.update("select", 0.0);
    make_assign_class_command(chunk, static_cast<std::uint8_t>(value))->apply(document);
    progress.update("select", 1.0);
}

}  // namespace alphashape
