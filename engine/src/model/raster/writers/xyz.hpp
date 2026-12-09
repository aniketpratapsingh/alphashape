#pragma once

/// @file xyz.hpp
/// @brief XYZ / TMS tile directory writer: `<dir>/{z}/{x}/{y}.png` (or `.jpg`),
/// plus an optional `scheme.json` and, for TMS rows, a `tilemapresource.xml`.

#include <string>

#include "model/raster/writers/tile_pyramid.hpp"

namespace alphashape {

struct XyzOptions {
    /// false: XYZ rows counted from the top (slippy map). true: TMS rows counted
    /// from the bottom.
    bool tms_rows = false;
    /// Write `scheme.json` (and `tilemapresource.xml` for TMS rows).
    bool write_metadata = true;
    std::string title = "tiles";
};

/// Runs `produce` and writes the tile tree under `directory` (created if
/// needed). Returns the pyramid summary.
/// @throws ProjectIOError when a file cannot be written.
PyramidInfo write_xyz_tree(const std::string& directory, const PyramidProducer& produce,
                           const XyzOptions& options = {});

}  // namespace alphashape
