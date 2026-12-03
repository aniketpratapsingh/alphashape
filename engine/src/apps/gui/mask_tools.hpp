#pragma once

// Mask editing primitives for the Photo view's mask tools (WP-15.15, M15 section 4.10).
//
// Nothing here knows about Qt widgets or the document. A MaskEditSession holds the working copy
// of ONE camera's mask at the camera's full resolution, and the tools (rectangle, intelligent
// scissors, paint brush, magic wand) edit that copy. The caller (PhotoView) diffs the working
// copy against the original when the gesture ends and commits the difference as one undoable
// command, so a stroke is one undo entry however many dabs it took.
//
// Meaning of Add and Subtract. The overlay the user sees is the MASKED region (the pixels the
// pipeline ignores), so "Add" grows the masked region and "Subtract" shrinks it. What byte that
// is depends on the mask's polarity:
//   * invert == false  a byte >= 128 means "use this pixel", so Add writes 0 and Subtract 255;
//   * invert == true   the meaning flips: Add writes 255 and Subtract 0.
//
// Intelligent scissors (live wire): a Dijkstra search over a cost derived from the image
// gradient. The search runs on a copy reduced to at most kLiveWireMaxSide pixels (a 20 MP photo
// would otherwise cost seconds per click) and the path is scaled back; the endpoints are exact
// and the path stays within one reduction step of the full-resolution optimum.

#include <cstdint>
#include <vector>

#include "common/commands/mask_commands.hpp"
#include "image/image.hpp"

namespace alphashape::gui {

enum class MaskEditMode { Add, Subtract };

/// A point in continuous image coordinates; (0, 0) is the top-left corner of the first pixel,
/// so pixel (x, y) covers [x, x + 1) x [y, y + 1).
struct MaskPoint {
    double x = 0.0;
    double y = 0.0;
};

/// Longest side of the image the live wire searches on.
inline constexpr int kLiveWireMaxSide = 2048;

/// The cheapest path along strong image edges from `from` to `to` (both in image pixels), as a
/// polyline that starts at `from` and ends at `to`. Falls back to the straight segment for a
/// degenerate image. An empty `image` yields the straight segment.
std::vector<MaskPoint> live_wire_path(const Image& image, MaskPoint from, MaskPoint to);

class MaskEditSession {
public:
    /// `bytes` must hold width * height bytes (throws ValueError otherwise).
    MaskEditSession(int width, int height, std::vector<std::uint8_t> bytes, bool invert);

    int width() const { return width_; }
    int height() const { return height_; }
    const std::vector<std::uint8_t>& original() const { return original_; }
    const std::vector<std::uint8_t>& working() const { return working_; }

    /// The byte Add / Subtract writes at full strength under this mask's polarity.
    std::uint8_t byte_for(MaskEditMode mode) const;

    /// Fill the rectangle spanned by the pixels under `a` and `b` (both corners included,
    /// clamped to the mask). Returns the number of pixels covered.
    std::size_t fill_rect(MaskPoint a, MaskPoint b, MaskEditMode mode);

    /// One brush dab: a disc of `radius` pixels centred on `centre`. `hardness` in [0, 1]: at 1
    /// every pixel of the disc takes the target byte; below 1 the outer (1 - hardness) of the
    /// radius fades out, blending the target byte into the old one.
    void stamp(MaskPoint centre, double radius, double hardness, MaskEditMode mode);

    /// A stroke segment: dabs from `from` to `to` spaced at most radius / 4 apart (the first dab
    /// at `from` included).
    void stroke(MaskPoint from, MaskPoint to, double radius, double hardness, MaskEditMode mode);

    /// Magic wand: select the pixels whose colour lies within `tolerance` (0 to 100, percent of
    /// the largest RGB distance) of the colour under `seed`, either flood-filled from the seed
    /// (4-connected) or anywhere in the image. `image` must have this mask's size. Returns the
    /// number of pixels selected.
    std::size_t flood_select(MaskPoint seed, const Image& image, double tolerance,
                             bool contiguous, MaskEditMode mode);

    /// Fill the polygon (even-odd rule, pixel centres) given by `outline`.
    std::size_t fill_polygon(const std::vector<MaskPoint>& outline, MaskEditMode mode);

    /// True when the working copy differs from the original.
    bool changed() const;
    /// Bounding rectangle of the bytes that differ (empty when nothing changed).
    MaskRect changed_rect() const;
    /// The original / working bytes inside `rect`, row by row.
    std::vector<std::uint8_t> original_in(const MaskRect& rect) const;
    std::vector<std::uint8_t> working_in(const MaskRect& rect) const;

    /// Throw the edits away: the working copy goes back to the original.
    void discard();

private:
    std::size_t index(int x, int y) const {
        return static_cast<std::size_t>(y) * static_cast<std::size_t>(width_) +
               static_cast<std::size_t>(x);
    }
    void set_pixel(int x, int y, std::uint8_t target, double alpha);

    int width_ = 0;
    int height_ = 0;
    bool invert_ = false;
    std::vector<std::uint8_t> original_;
    std::vector<std::uint8_t> working_;
};

}  // namespace alphashape::gui
