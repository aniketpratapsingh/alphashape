#include "common/algorithm/ortho/seam_layer.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <utility>

#include "base/utils/error.hpp"

namespace alphashape::ortho {
namespace {

bool is_generated(const Shape& shape) {
    const auto it = shape.attributes.find(kGeneratedMarker);
    return it != shape.attributes.end() && it->second == kGeneratedBy;
}

/// The camera id named by attribute `name`, or -1 when the attribute is absent.
/// Throws ValueError for a value that is not an id of one of the chunk's cameras.
std::int32_t camera_attribute(const Chunk& chunk, const Shape& shape, const std::string& name) {
    const auto it = shape.attributes.find(name);
    if (it == shape.attributes.end()) {
        return -1;
    }
    long long value = -1;
    std::size_t used = 0;
    try {
        value = std::stoll(it->second, &used);
    } catch (const std::exception&) {
        used = 0;
    }
    if (used == 0 || used != it->second.size()) {
        throw ValueError("seamlines: shape " + std::to_string(shape.id) + " has attribute " +
                         name + "=\"" + it->second + "\", which is not a camera id");
    }
    const bool known = std::any_of(chunk.cameras().begin(), chunk.cameras().end(),
                                   [value](const Camera& camera) { return camera.id == value; });
    if (!known) {
        throw ValueError("seamlines: shape " + std::to_string(shape.id) + " names camera " +
                         std::to_string(value) + " in " + name + ", which this chunk does not have");
    }
    return static_cast<std::int32_t>(value);
}

}  // namespace

bool has_seam_constraints(const Chunk& chunk, const std::string& layer) {
    return std::any_of(chunk.shapes().features.begin(), chunk.shapes().features.end(),
                       [&layer](const Shape& shape) {
                           return shape.layer == layer && !is_generated(shape) &&
                                  shape.type != ShapeType::Point;
                       });
}

std::vector<SeamConstraint> collect_seam_constraints(const Chunk& chunk,
                                                     const elevation::SurfaceFrame& frame,
                                                     const RasterGrid& grid,
                                                     const std::string& layer) {
    std::vector<SeamConstraint> constraints;
    for (const Shape& shape : chunk.shapes().features) {
        if (shape.layer != layer || is_generated(shape) || shape.type == ShapeType::Point) {
            continue;
        }
        SeamConstraint constraint;
        constraint.source_id = shape.id;
        for (const Eigen::Vector3d& vertex : shape.vertices) {
            const Eigen::Vector3d plane = frame.to_plane(vertex);
            const Eigen::Vector2d px = grid.to_pixel(plane.x(), plane.y());
            constraint.points.push_back(SeamPoint{px.x(), px.y()});
        }
        const bool ring = shape.type == ShapeType::Polygon || shape.closed;
        const bool has_camera = shape.attributes.count("camera") != 0;
        if (ring && has_camera) {
            constraint.kind = SeamConstraint::Kind::Polygon;
            constraint.camera = camera_attribute(chunk, shape, "camera");
        } else if (shape.type == ShapeType::Polygon) {
            throw ValueError("seamlines: polygon " + std::to_string(shape.id) + " in layer \"" +
                             layer + "\" has no `camera` attribute");
        } else {
            constraint.kind = SeamConstraint::Kind::Seam;
            constraint.left = camera_attribute(chunk, shape, "left_camera");
            constraint.right = camera_attribute(chunk, shape, "right_camera");
            if (constraint.left < 0 && constraint.right < 0) {
                throw ValueError("seamlines: polyline " + std::to_string(shape.id) +
                                 " in layer \"" + layer +
                                 "\" has neither `left_camera` nor `right_camera`");
            }
            if (shape.closed && !constraint.points.empty()) {
                constraint.points.push_back(constraint.points.front());
            }
        }
        constraints.push_back(std::move(constraint));
    }
    return constraints;
}

std::size_t write_seam_chains(Chunk& chunk, const elevation::SurfaceFrame& frame,
                              const RasterGrid& grid, const std::vector<SeamChain>& chains,
                              const std::string& layer) {
    std::vector<Shape>& features = chunk.shapes().features;
    features.erase(std::remove_if(features.begin(), features.end(),
                                  [&layer](const Shape& shape) {
                                      return shape.layer == layer && is_generated(shape);
                                  }),
                   features.end());
    // Drop group memberships of the shapes just removed.
    for (ShapeGroup& group : chunk.shapes().groups) {
        group.members.erase(
            std::remove_if(group.members.begin(), group.members.end(),
                           [&features](std::int32_t id) {
                               return std::none_of(features.begin(), features.end(),
                                                   [id](const Shape& s) { return s.id == id; });
                           }),
            group.members.end());
    }
    std::size_t written = 0;
    for (const SeamChain& chain : chains) {
        if (chain.points.size() < 2) {
            continue;
        }
        Shape shape;
        shape.id = chunk.allocate_id();
        shape.type = ShapeType::Polyline;
        shape.closed = chain.closed;
        shape.layer = layer;
        shape.label = "seam " + std::to_string(chain.left) + "|" + std::to_string(chain.right);
        shape.attributes["left_camera"] = std::to_string(chain.left);
        shape.attributes["right_camera"] = std::to_string(chain.right);
        shape.attributes[kGeneratedMarker] = kGeneratedBy;
        for (const SeamPoint& point : chain.points) {
            const double x = grid.origin_x + point.x * grid.pixel_size_x;
            const double y = grid.origin_y - point.y * grid.pixel_size_y;
            shape.vertices.push_back(frame.to_local(Eigen::Vector3d(x, y, 0.0)));
        }
        features.push_back(std::move(shape));
        ++written;
    }
    return written;
}

}  // namespace alphashape::ortho
