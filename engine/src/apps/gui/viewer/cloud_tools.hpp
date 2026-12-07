#pragma once

// Point-cloud display and editing tools of the 3-D view. Pure data and geometry: no Qt, no
// graphics API, so every piece is unit-tested without a window.
//
//   * PointCloudRenderMode: how the dense cloud is coloured (Solid, Colors, Classes, Confidence,
//     Elevation, Normal, Selection highlight). build_scene() consumes it through
//     BuildOptions::cloud_mode.
//   * ClassBrush: the classification brush. A stroke is a run of dabs (a world-space sphere
//     round a picked point); the classes are painted into a private copy, and ending the stroke
//     yields ONE undoable command, so a stroke is one entry in the undo history.
//   * Screen-space selection: the points whose projection falls inside a rectangle or a lasso.
//   * selection_count_line(): the live count line the cloud dialogs show.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "common/commands/command.hpp"
#include "model/cloud/cloud_ops.hpp"
#include "model/mesh/point_cloud.hpp"

namespace alphashape {
class Chunk;
class Document;
}  // namespace alphashape

namespace alphashape::gui {

/// The document's active chunk, read-only (nullptr when there is none). Document::active_chunk()
/// is non-const, so code that holds a const Document under the shared lock needs this.
const Chunk* active_chunk_of_document(const Document& document);

// --- Display modes -------------------------------------------------------------------------

enum class PointCloudRenderMode : std::uint8_t {
    Solid,                ///< one flat theme colour
    Colors,               ///< the stored colours (the theme colour for an uncoloured cloud)
    Classes,              ///< the class palette (viewer/cloud_palette.hpp)
    Confidence,           ///< confidence on a colour ramp
    Elevation,            ///< Z on a colour ramp
    Normal,               ///< the normal mapped into RGB
    SelectionHighlight,   ///< stored colours, with the selected points in the selection colour
};

/// Every mode, in menu order.
const std::vector<PointCloudRenderMode>& all_render_modes();
/// Stable English name ("Solid", "Colors", ...), also the settings value.
const char* render_mode_name(PointCloudRenderMode mode);
/// The mode named `name`; Colors for an unknown name.
PointCloudRenderMode parse_render_mode(const std::string& name);

/// Value ranges the ramps are normalised over.
struct CloudColourScale {
    float z_min = 0.0F;
    float z_max = 1.0F;
    float confidence_min = 0.0F;
    float confidence_max = 1.0F;
};

/// The ranges of `cloud`'s Z and (when present) confidence.
CloudColourScale colour_scale_for(const PointCloud& cloud);

/// Colour ramp of t in 0..1 (clamped): dark blue through teal and green to yellow.
Eigen::Vector3f ramp_colour(float t);

/// Fixed colours a mode falls back on.
struct CloudDisplayColours {
    Eigen::Vector3f theme = Eigen::Vector3f(0.73F, 0.78F, 0.82F);      ///< no colour data
    Eigen::Vector3f selection = Eigen::Vector3f(0.21F, 0.74F, 0.69F);  ///< selected points
};

/// The colour of point `index` in `mode`. A mode whose attribute the cloud lacks (no classes,
/// no confidence, no normals) draws the theme colour, as an uncoloured cloud does.
Eigen::Vector3f point_display_colour(const PointCloud& cloud, std::size_t index,
                                     PointCloudRenderMode mode, const CloudColourScale& scale,
                                     const CloudDisplayColours& colours);

// --- Classification brush -----------------------------------------------------------------

struct BrushOptions {
    /// Class painted by a normal stroke (0..17).
    std::uint8_t class_value = 2;
    /// Shift: paint Unclassified instead of `class_value`.
    bool erase = false;
    /// Ctrl: keep the world radius of the first dab for the whole stroke instead of re-deriving
    /// it from the depth of every dab.
    bool constant_size = false;
    /// Brush radius on screen, pixels.
    double radius_px = 24.0;
};

/// World-space length of `pixels` screen pixels at the depth of `at`, measured across the view.
/// `view_projection` is the camera's projection * view; the image is `width` x `height` pixels.
double world_radius_at(const Eigen::Matrix4d& view_projection, int width, int height,
                       const Eigen::Vector3d& at, double pixels);

class ClassBrush {
public:
    /// Start a stroke over `cloud`: the classes are copied (a cloud without classes starts as
    /// all Unclassified). A stroke already in progress is dropped.
    void begin(const PointCloud& cloud, const BrushOptions& options);

    bool active() const { return active_; }
    const BrushOptions& options() const { return options_; }

    /// The class value this stroke paints.
    std::uint8_t paint_value() const;

    /// The world radius to use for a dab at depth point `hit`: from `radius_px` through
    /// world_radius_at(), or (constant size) the radius of the first dab.
    double radius_for(const Eigen::Matrix4d& view_projection, int width, int height,
                      const Eigen::Vector3d& hit);

    /// Paint every point within `world_radius` of `hit` (the cloud must be the one given to
    /// begin()). Returns how many points changed class.
    std::size_t dab(const PointCloud& cloud, const Eigen::Vector3d& hit, double world_radius);

    /// Points whose class this stroke has changed so far.
    std::size_t changed() const { return changed_; }
    /// The working classes (one per point), for previews and tests.
    const std::vector<std::uint8_t>& classes() const { return classes_; }

    /// Finish the stroke. One command that installs the painted classes, or nullptr when
    /// nothing changed. The brush is idle afterwards.
    std::unique_ptr<AbstractCommand> end(std::int32_t chunk_id);

    /// Drop the stroke without a command.
    void cancel();

private:
    BrushOptions options_;
    std::vector<std::uint8_t> original_;
    std::vector<std::uint8_t> classes_;
    std::size_t changed_ = 0;
    double first_world_radius_ = 0.0;
    bool have_first_radius_ = false;
    bool active_ = false;
};

// --- Screen-space selection ----------------------------------------------------------------

/// A rectangle as a four-corner polygon, from two opposite corners in pixels.
std::vector<Eigen::Vector2d> rect_polygon(const Eigen::Vector2d& a, const Eigen::Vector2d& b);

/// One byte per position: 1 when its projection lies inside `polygon_px` (even-odd rule, pixels,
/// origin top-left) and in front of the camera. This is an x-ray selection: occluded points count.
/// Fewer than three polygon vertices select nothing.
std::vector<std::uint8_t> select_in_screen_polygon(
    const std::vector<Eigen::Vector3d>& positions, const Eigen::Matrix4d& view_projection,
    int width, int height, const std::vector<Eigen::Vector2d>& polygon_px);

/// The point nearest the eye whose projection is within `tolerance_px` of `pixel`; nullopt when
/// there is none. Used to find the depth a brush stroke or a click works at.
struct PickedPoint {
    std::size_t index = 0;
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
};
bool pick_nearest_to_pixel(const std::vector<Eigen::Vector3d>& positions,
                           const Eigen::Matrix4d& view_projection, int width, int height,
                           const Eigen::Vector2d& pixel, double tolerance_px, PickedPoint* out);

/// `hits` folded into `current` (empty = nothing selected) per `mode`; the same rules as the
/// engine's combine_selection(), for flag vectors that do not belong to a PointCloud (mesh
/// vertices). A `current` of the wrong length counts as empty.
std::vector<std::uint8_t> combine_flags(const std::vector<std::uint8_t>& current,
                                        const std::vector<std::uint8_t>& hits,
                                        cloud::SelectCombine mode);

// --- Count line ----------------------------------------------------------------------------

/// "4 218 932 points · 12.4% selected" (groups of three digits separated by spaces, the
/// percentage to one decimal). "No points" for an empty cloud.
std::string selection_count_line(std::size_t points, std::size_t selected);

}  // namespace alphashape::gui
