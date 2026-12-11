#pragma once

// Prescription maps: split a continuous index raster (NDVI, NDRE, ...) into a
// small number of management zones and trace each zone's outline as polygons.
//
// The zone raster holds 1-based zone labels; a cell with no index value is
// nodata. The breaks are either explicit (ascending thresholds) or the
// quantiles of the valid index values, so each zone holds roughly the same
// number of cells. The polygons come from marching squares on each zone's
// binary mask, simplified with Douglas-Peucker, and carry the zone number and
// the zone's mean index as attributes.

#include <cstddef>
#include <string>
#include <vector>

#include "common/core/shapes.hpp"
#include "model/raster/geo_raster.hpp"

namespace alphashape {

/// The shape layer the zone polygons land in.
inline constexpr const char* kPrescriptionLayer = "prescription";

struct PrescriptionOptions {
    /// Number of zones when `breaks` is empty. Must be >= 2.
    int zones = 3;
    /// Ascending thresholds that override the quantiles. When non-empty the
    /// zone count is breaks.size() + 1.
    std::vector<double> breaks;
    /// Douglas-Peucker tolerance for the zone outlines, in raster cells.
    double simplify_tolerance = 0.5;
};

/// One zone's summary.
struct PrescriptionZone {
    int zone = 0;            ///< 1-based label
    double min_index = 0.0;  ///< lowest index value in the zone
    double max_index = 0.0;  ///< highest index value in the zone
    double mean_index = 0.0; ///< mean index value in the zone
    std::size_t cells = 0;   ///< number of cells in the zone
};

struct PrescriptionResult {
    /// Zone labels 1..N; NaN where the index is nodata.
    GeoRaster<float> zone_raster;
    /// One entry per zone that has at least one cell, ordered by zone number.
    std::vector<PrescriptionZone> zones;
    /// Zone outlines in layer "prescription", with attributes "zone" and
    /// "mean_index".
    ShapeLayer polygons;
};

/// Builds the zone raster and polygons from `index`. Throws ValueError for an
/// empty raster, a zone count below 2, non-ascending breaks, or a negative
/// simplification tolerance.
PrescriptionResult build_prescription(const GeoRaster<float>& index,
                                      const PrescriptionOptions& options = {});

}  // namespace alphashape
