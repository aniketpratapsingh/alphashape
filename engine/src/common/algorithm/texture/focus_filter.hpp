#pragma once

// Out-of-focus filter for texturing.
//
// A photograph can be sharp in one part and blurred in another (shallow depth of
// field, motion, a smudge). When such a view is the best one for a face it paints
// a soft patch into the texture although another view holds the detail. This
// header builds, per photograph, a low-resolution map of where the picture is in
// focus, using the same defocus detector the photo-quality tools use. The baker
// then drops a view at texels where its map says "blurred", as long as another
// view remains for that texel.
//
// The detector is relative to the photograph's own median sharpness, so a
// photograph that is blurred everywhere is NOT flagged: only regions that are
// soft compared with the rest of the same picture are.

#include <cstdint>
#include <vector>

#include "common/algorithm/photos/defocus.hpp"
#include "image/image.hpp"

namespace alphashape::texturing {

struct FocusOptions {
    /// Photographs whose long side exceeds this are box-downsampled by an integer
    /// factor before the analysis; the map is kept at that reduced size.
    int working_long_side = 1024;
    DefocusOptions defocus;
};

/// Per-photograph in-focus map at (possibly) reduced resolution.
struct FocusMap {
    int width = 0;   ///< map size; 0 = empty map (everything counts as sharp)
    int height = 0;
    int source_width = 0;   ///< size of the photograph the map describes
    int source_height = 0;
    std::vector<std::uint8_t> sharp;  ///< 255 = in focus, 0 = defocused

    bool empty() const { return sharp.empty(); }
    /// True when the photograph is in focus at pixel (px, py) given in
    /// photograph pixel coordinates (edge origin, as projected points are).
    /// An empty map, or a point outside it, reports in focus.
    bool sharp_at(double px, double py) const;
    /// Fraction of map pixels that are defocused, 0 for an empty map.
    double defocused_fraction() const;
};

/// Build the focus map of one photograph (1 or 3 channels). An empty image gives
/// an empty map.
FocusMap compute_focus_map(const Image& image, const FocusOptions& options = {});

}  // namespace alphashape::texturing
