#include "common/algorithm/ortho/build_orthomosaic_task.hpp"

#include <algorithm>
#include <chrono>
#include <exception>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <functional>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "base/platform/env.hpp"
#include "base/io/scratch_dir.hpp"
#include "base/platform/memory.hpp"
#include "common/algorithm/elevation/dem_builder.hpp"
#include "common/algorithm/elevation/interpolate.hpp"
#include "model/crs/coordinate_system.hpp"
#include "model/raster/band_image.hpp"
#include "model/raster/reproject.hpp"
#include "common/algorithm/ortho/blend.hpp"
#include "common/algorithm/ortho/colour_model.hpp"
#include "common/algorithm/ortho/fill_holes_detail.hpp"
#include "common/algorithm/ortho/gain.hpp"
#include "common/algorithm/ortho/ghosting.hpp"
#include "common/algorithm/ortho/orthorectify.hpp"
#include "common/algorithm/ortho/photo_tile_store.hpp"
#include "common/algorithm/ortho/render_model.hpp"
#include "common/algorithm/ortho/roof_edges.hpp"
#include "common/algorithm/ortho/seam_layer.hpp"
#include "common/algorithm/ortho/seam_shapes.hpp"
#include "common/algorithm/ortho/seamlines.hpp"
#include "common/io/camera_image.hpp"
#include "model/camera/film_geometry.hpp"
#include "common/algorithm/ortho/texture_fill.hpp"
#include "common/core/assets.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/core/memory_budget.hpp"
#include "common/core/out_of_core_policy.hpp"
#include "common/tasks/checkpoint.hpp"
#include "image/io/image_io.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

/// The tolerance (metres) the DEM must stand above the marching ray before the
/// cell counts as occluded. A quarter DEM cell is the scale of the interpolant's
/// own error over one cell, so it does not hide genuine walls.
constexpr double kOcclusionToleranceCells = 0.25;

/// Long side of the per-camera mesh depth buffer (visibility = "mesh").
constexpr int kMeshDepthMaxSide = 1536;

/// Round to three significant figures, matching BuildDem's automatic-resolution
/// contract (0.101 -> 0.101, 0.12334 -> 0.123).
double round_sig3(double v) {
    if (!(v > 0.0) || !std::isfinite(v)) {
        return v;
    }
    const double magnitude = std::floor(std::log10(v));
    const double scale = std::pow(10.0, 2.0 - magnitude);
    return std::round(v * scale) / scale;
}

/// Round UP to three significant figures (0.12334 -> 0.124). Used when a value
/// is raised to bring an estimate DOWN: rounding to nearest could land back on
/// the far side of the target and make the caller loop.
double ceil_sig3(double v) {
    if (!(v > 0.0) || !std::isfinite(v)) {
        return v;
    }
    const double magnitude = std::floor(std::log10(v));
    const double scale = std::pow(10.0, 2.0 - magnitude);
    // The epsilon absorbs the float round trip in v * scale: an exact 17 that
    // lands on 17.000000000000004 must not become 18.
    return std::ceil(v * scale - 1e-9 * std::abs(v * scale)) / scale;
}

/// A short decimal for a message ("0.019", "12.3"), never scientific notation.
std::string format_number(double v) {
    std::ostringstream out;
    out.precision(3);
    out << v;
    return out.str();
}

double median_of(std::vector<double> values) {
    if (values.empty()) {
        return 0.0;
    }
    const std::size_t mid = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid),
                     values.end());
    double median = values[mid];
    if (values.size() % 2 == 0) {
        const double lo = *std::max_element(
            values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid));
        median = 0.5 * (lo + median);
    }
    return median;
}

/// Bilinear, nodata-aware height sample on a raster grid (the same rule the
/// orthorectifier uses); returns `nodata` when nothing valid contributes or the
/// point is off the grid.
template <typename Raster>
double sample_grid(const Raster& raster, float nodata, double x, double y) {
    const RasterGrid& grid = raster.grid;
    const Eigen::Vector2d c = grid.to_pixel(x, y);
    const double cf = c.x() - 0.5;
    const double rf = c.y() - 0.5;
    const int c0 = static_cast<int>(std::floor(cf));
    const int r0 = static_cast<int>(std::floor(rf));
    const double fx = cf - static_cast<double>(c0);
    const double fy = rf - static_cast<double>(r0);
    double sum = 0.0;
    double weight = 0.0;
    for (int dr = 0; dr <= 1; ++dr) {
        for (int dc = 0; dc <= 1; ++dc) {
            const int col = c0 + dc;
            const int row = r0 + dr;
            if (!grid.contains_pixel(col, row)) {
                continue;
            }
            const float h = raster.at(col, row);
            if (h == nodata || std::isnan(h)) {
                continue;
            }
            const double w = (dc == 0 ? 1.0 - fx : fx) * (dr == 0 ? 1.0 - fy : fy);
            sum += w * static_cast<double>(h);
            weight += w;
        }
    }
    if (weight <= 0.0) {
        return static_cast<double>(nodata);
    }
    return sum / weight;
}

/// Median of the valid heights on `raster`.
double median_height(const GeoRaster<float>& raster, float nodata) {
    std::vector<double> heights;
    heights.reserve(raster.data.size());
    for (const float h : raster.data) {
        if (h != nodata && std::isfinite(h)) {
            heights.push_back(static_cast<double>(h));
        }
    }
    return median_of(std::move(heights));
}

// -- a store-backed DEM, read without materialising it ------------------------
//
// A DEM that lives in an on-disk store is never copied into one grid. The run
// reads (a) the whole-surface statistics it needs by streaming row bands once,
// (b) the few scattered samples the automatic cell measurement needs through a
// small tile cache, and (c) one window per processing block, wide enough that
// the block's rectification sees the same heights the whole raster would give.

/// Rows of a streamed DEM read at once: about 16 MiB of heights.
int dem_band_rows(const RasterGrid& grid) {
    constexpr std::size_t kBandBytes = std::size_t{16} << 20U;
    const std::size_t row_bytes = sizeof(float) * static_cast<std::size_t>(std::max(grid.width, 1));
    return static_cast<int>(std::clamp<std::size_t>(kBandBytes / row_bytes, 1U,
                                                    static_cast<std::size_t>(std::max(grid.height, 1))));
}

/// Calls `visit(first_row, rows, data)` for consecutive row bands of `dem`
/// (row-major, `rows * width` heights), top to bottom, each band read once.
template <typename Visit>
void for_each_dem_band(const Elevation& dem, Visit&& visit) {
    const RasterGrid& grid = dem.raster.grid;
    if (grid.width <= 0 || grid.height <= 0) {
        return;
    }
    const int band_rows = dem_band_rows(grid);
    std::vector<float> band(static_cast<std::size_t>(band_rows) *
                            static_cast<std::size_t>(grid.width));
    for (int y = 0; y < grid.height; y += band_rows) {
        const int rows = std::min(band_rows, grid.height - y);
        dem.read_window(0, y, grid.width, rows, band.data());
        visit(y, rows, band.data());
    }
}

/// The lowest and highest valid height of a streamed DEM. `finite_only` selects
/// the validity rule: false is surface_height_range's (not nodata, not NaN),
/// true is the automatic-cell measurement's (not nodata, finite).
struct StreamedRange {
    double lowest = std::numeric_limits<double>::infinity();
    double highest = -std::numeric_limits<double>::infinity();
};

StreamedRange streamed_height_range(const Elevation& dem, bool finite_only) {
    StreamedRange range;
    const float nodata = dem.nodata;
    for_each_dem_band(dem, [&](int, int rows, const float* data) {
        const std::size_t count =
            static_cast<std::size_t>(rows) * static_cast<std::size_t>(dem.raster.grid.width);
        for (std::size_t i = 0; i < count; ++i) {
            const float h = data[i];
            if (h == nodata || (finite_only ? !std::isfinite(h) : std::isnan(h))) {
                continue;
            }
            range.lowest = std::min(range.lowest, static_cast<double>(h));
            range.highest = std::max(range.highest, static_cast<double>(h));
        }
    });
    return range;
}

/// ortho::surface_height_percentile over a streamed DEM: the same every-k-th
/// linear cell subsample (k = 1 up to 1e6 cells), the same rank, so the value is
/// the one the in-memory raster gives.
double streamed_height_percentile(const Elevation& dem, double fraction) {
    if (!(fraction >= 0.0) || !(fraction <= 1.0) || !std::isfinite(fraction)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    constexpr std::size_t kMaxSamples = 1000000;
    const RasterGrid& grid = dem.raster.grid;
    const std::size_t width = static_cast<std::size_t>(std::max(grid.width, 0));
    const std::size_t cells = width * static_cast<std::size_t>(std::max(grid.height, 0));
    const std::size_t stride = cells > kMaxSamples ? (cells + kMaxSamples - 1) / kMaxSamples : 1;
    const float nodata = dem.nodata;
    std::vector<double> samples;
    samples.reserve(cells / stride + 1);
    std::size_t next = 0;  // the next linear index to take
    for_each_dem_band(dem, [&](int first_row, int rows, const float* data) {
        const std::size_t begin = static_cast<std::size_t>(first_row) * width;
        const std::size_t end = begin + static_cast<std::size_t>(rows) * width;
        for (; next < end; next += stride) {
            const float h = data[next - begin];
            if (h == nodata || std::isnan(h)) {
                continue;
            }
            samples.push_back(static_cast<double>(h));
        }
    });
    if (samples.empty()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const std::size_t rank = static_cast<std::size_t>(
        std::min<double>(fraction * static_cast<double>(samples.size() - 1),
                         static_cast<double>(samples.size() - 1)));
    std::nth_element(samples.begin(), samples.begin() + static_cast<std::ptrdiff_t>(rank),
                     samples.end());
    return samples[rank];
}

/// A monotone 32-bit key for a float: key order equals numeric order (NaN is
/// never keyed).
std::uint32_t float_order_key(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof bits);
    return (bits & 0x80000000U) != 0U ? ~bits : (bits | 0x80000000U);
}

float float_from_order_key(std::uint32_t key) {
    const std::uint32_t bits = (key & 0x80000000U) != 0U ? (key & 0x7FFFFFFFU) : ~key;
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof value);
    return value;
}

/// median_height over a streamed DEM, exactly: the valid (not nodata, finite)
/// heights' median by two counting passes over their order keys (the top 16 bits
/// pick the bucket holding each wanted rank, the low 16 bits place it), so no
/// sample array is ever built.
double streamed_median_height(const Elevation& dem) {
    const float nodata = dem.nodata;
    const auto valid = [nodata](float h) { return h != nodata && std::isfinite(h); };
    std::vector<std::uint64_t> upper(65536, 0);
    std::uint64_t total = 0;
    for_each_dem_band(dem, [&](int, int rows, const float* data) {
        const std::size_t count =
            static_cast<std::size_t>(rows) * static_cast<std::size_t>(dem.raster.grid.width);
        for (std::size_t i = 0; i < count; ++i) {
            if (valid(data[i])) {
                ++upper[float_order_key(data[i]) >> 16U];
                ++total;
            }
        }
    });
    if (total == 0) {
        return 0.0;
    }
    // The 0-based ranks median_of reads: the middle one, plus the one below it
    // for an even count.
    const std::uint64_t mid = total / 2;
    std::vector<std::uint64_t> ranks;
    if (total % 2 == 0) {
        ranks.push_back(mid - 1);
    }
    ranks.push_back(mid);
    struct Wanted {
        std::uint32_t bucket = 0;
        std::uint64_t within = 0;  // rank inside the bucket
    };
    std::vector<Wanted> wanted;
    for (const std::uint64_t rank : ranks) {
        std::uint64_t seen = 0;
        for (std::uint32_t bucket = 0; bucket < upper.size(); ++bucket) {
            if (rank < seen + upper[bucket]) {
                wanted.push_back({bucket, rank - seen});
                break;
            }
            seen += upper[bucket];
        }
    }
    std::vector<std::uint32_t> lower_buckets;
    for (const Wanted& w : wanted) {
        if (std::find(lower_buckets.begin(), lower_buckets.end(), w.bucket) ==
            lower_buckets.end()) {
            lower_buckets.push_back(w.bucket);
        }
    }
    std::vector<std::vector<std::uint64_t>> lower(lower_buckets.size(),
                                                  std::vector<std::uint64_t>(65536, 0));
    for_each_dem_band(dem, [&](int, int rows, const float* data) {
        const std::size_t count =
            static_cast<std::size_t>(rows) * static_cast<std::size_t>(dem.raster.grid.width);
        for (std::size_t i = 0; i < count; ++i) {
            if (!valid(data[i])) {
                continue;
            }
            const std::uint32_t key = float_order_key(data[i]);
            for (std::size_t b = 0; b < lower_buckets.size(); ++b) {
                if ((key >> 16U) == lower_buckets[b]) {
                    ++lower[b][key & 0xFFFFU];
                }
            }
        }
    });
    std::vector<double> values;
    for (const Wanted& w : wanted) {
        const std::size_t b = static_cast<std::size_t>(
            std::find(lower_buckets.begin(), lower_buckets.end(), w.bucket) -
            lower_buckets.begin());
        std::uint64_t seen = 0;
        for (std::uint32_t low = 0; low < 65536U; ++low) {
            if (w.within < seen + lower[b][low]) {
                values.push_back(static_cast<double>(
                    float_from_order_key((w.bucket << 16U) | low)));
                break;
            }
            seen += lower[b][low];
        }
    }
    if (values.size() != ranks.size()) {
        return 0.0;  // unreachable: every rank lies inside the counted total
    }
    // Even count: the mean of the two middle samples; odd: the middle one.
    return values.size() == 2 ? 0.5 * (values[0] + values[1]) : values[0];
}

/// Random single-cell reads of a store-backed DEM through a small LRU of square
/// chunks, for the few scattered samples the automatic cell measurement takes.
/// It has the `grid` / `at(col, row)` shape sample_grid() reads, so the very
/// same sampler runs on it as on an in-memory raster.
class StreamedDemCells {
public:
    explicit StreamedDemCells(const Elevation& dem) : grid(dem.raster.grid), dem_(dem) {}

    const RasterGrid grid;

    float at(int col, int row) const {
        if (!grid.contains_pixel(col, row)) {
            return dem_.nodata;
        }
        const int cx = col / kSide;
        const int cy = row / kSide;
        const std::uint64_t key =
            (static_cast<std::uint64_t>(cy) << 32U) | static_cast<std::uint64_t>(cx);
        const std::lock_guard<std::mutex> lock(mutex_);
        auto found = index_.find(key);
        if (found == index_.end()) {
            Block block;
            block.key = key;
            block.x0 = cx * kSide;
            block.width = std::min(kSide, grid.width - block.x0);
            const int y0 = cy * kSide;
            const int height = std::min(kSide, grid.height - y0);
            block.data.resize(static_cast<std::size_t>(block.width) *
                              static_cast<std::size_t>(height));
            dem_.read_window(block.x0, y0, block.width, height, block.data.data());
            chunks_.push_front(std::move(block));
            found = index_.emplace(key, chunks_.begin()).first;
            while (chunks_.size() > kMaxChunks) {
                index_.erase(chunks_.back().key);
                chunks_.pop_back();
            }
        } else {
            chunks_.splice(chunks_.begin(), chunks_, found->second);
        }
        const Block& hit = *found->second;
        return hit.data[static_cast<std::size_t>(row - cy * kSide) *
                            static_cast<std::size_t>(hit.width) +
                        static_cast<std::size_t>(col - hit.x0)];
    }

private:
    static constexpr int kSide = 256;
    static constexpr std::size_t kMaxChunks = 64;  // 16 MiB

    struct Block {
        std::uint64_t key = 0;
        int x0 = 0;
        int width = 0;
        std::vector<float> data;
    };

    const Elevation& dem_;
    mutable std::mutex mutex_;
    mutable std::list<Block> chunks_;
    mutable std::unordered_map<std::uint64_t, std::list<Block>::iterator> index_;
};

/// A rectangle of the plane frame, in the grid's own units.
struct PlaneBox {
    double min_x = 0.0;
    double max_x = 0.0;
    double min_y = 0.0;
    double max_y = 0.0;
};

/// The plane-frame box of a grid.
PlaneBox plane_box_of(const RasterGrid& grid) {
    PlaneBox box;
    box.min_x = grid.origin_x;
    box.max_x = grid.origin_x + static_cast<double>(grid.width) * grid.pixel_size_x;
    box.max_y = grid.origin_y;
    box.min_y = grid.origin_y - static_cast<double>(grid.height) * grid.pixel_size_y;
    return box;
}

/// `region` grown to everything an occlusion march from a cell inside it can
/// read. A ray runs from the ground point P toward the camera centre C and is
/// dropped once its height passes `highest + tolerance` (see orthorectify()), so
/// it covers the fraction f = (highest + tolerance - P.z) / (C.z - P.z) of the
/// way to C. That fraction only grows as P gets lower and P.z >= `lowest`, so
/// f <= (highest + tolerance - lowest) / (C.z - lowest) for a camera above the
/// ceiling, and 1 for one below it (the ray then runs to the camera). The point a
/// ray reaches is (1 - f) P + f C, so the box is the hull of the region and of
/// that map applied to it. The caller adds its own few-cell pad for the bilinear
/// footprint, the normal's neighbours and the step.
PlaneBox march_reach_box(const PlaneBox& region, const std::vector<Eigen::Vector3d>& centres,
                         double lowest, double highest, double tolerance) {
    PlaneBox box = region;
    const double ceiling = highest + tolerance;
    for (const Eigen::Vector3d& c : centres) {
        double f = 1.0;
        if (c.z() > ceiling && c.z() > lowest) {
            f = std::min(1.0, (ceiling - lowest) / (c.z() - lowest) * 1.0001 + 1e-9);
        }
        box.min_x = std::min(box.min_x, (1.0 - f) * region.min_x + f * c.x());
        box.max_x = std::max(box.max_x, (1.0 - f) * region.max_x + f * c.x());
        box.min_y = std::min(box.min_y, (1.0 - f) * region.min_y + f * c.y());
        box.max_y = std::max(box.max_y, (1.0 - f) * region.max_y + f * c.y());
    }
    return box;
}

/// Reads the DEM window one processing block needs from a store-backed DEM, as a
/// GeoRaster on a grid whose origin is shifted onto the window (so the
/// orthorectifier's own sampling runs on it unchanged). The window is clipped to
/// the DEM, so its edges that coincide with the DEM's are the DEM's own edges.
class StreamedSurfaceWindows {
public:
    explicit StreamedSurfaceWindows(const Elevation& dem) : dem_(dem) {}

    /// The heights covering `box` plus `pad_cells` DEM cells on every side. The
    /// reference is valid until the next read().
    const GeoRaster<float>& read(const PlaneBox& box, int pad_cells) {
        const RasterGrid& g = dem_.raster.grid;
        const double width = static_cast<double>(g.width);
        const double height = static_cast<double>(g.height);
        const auto clamp_cell = [](double v, double hi) {
            if (!std::isfinite(v)) {
                return v > 0.0 ? hi : 0.0;
            }
            return std::clamp(v, 0.0, hi);
        };
        const double pad = static_cast<double>(pad_cells);
        const double col_lo = clamp_cell(std::floor((box.min_x - g.origin_x) / g.pixel_size_x) - pad,
                                         width);
        const double col_hi = clamp_cell(std::ceil((box.max_x - g.origin_x) / g.pixel_size_x) + pad,
                                         width);
        const double row_lo = clamp_cell(std::floor((g.origin_y - box.max_y) / g.pixel_size_y) - pad,
                                         height);
        const double row_hi = clamp_cell(std::ceil((g.origin_y - box.min_y) / g.pixel_size_y) + pad,
                                         height);
        int x0 = static_cast<int>(col_lo);
        int y0 = static_cast<int>(row_lo);
        int w = static_cast<int>(col_hi) - x0;
        int h = static_cast<int>(row_hi) - y0;
        window_.channels = 1;
        if (w <= 0 || h <= 0) {
            // The block lies off the DEM: one nodata cell keeps the raster
            // non-empty and every sample on it reads "no ground".
            x0 = 0;
            y0 = 0;
            w = 1;
            h = 1;
            window_.data.assign(1, dem_.nodata);
        } else {
            window_.data.resize(static_cast<std::size_t>(w) * static_cast<std::size_t>(h));
            dem_.read_window(x0, y0, w, h, window_.data.data());
        }
        window_.grid.width = w;
        window_.grid.height = h;
        window_.grid.pixel_size_x = g.pixel_size_x;
        window_.grid.pixel_size_y = g.pixel_size_y;
        window_.grid.origin_x = g.origin_x + static_cast<double>(x0) * g.pixel_size_x;
        window_.grid.origin_y = g.origin_y - static_cast<double>(y0) * g.pixel_size_y;
        return window_;
    }

private:
    const Elevation& dem_;
    GeoRaster<float> window_;
};

/// The largest cell count an output grid may have. RasterGrid holds int
/// dimensions, so a single side above this (or a product above it) would
/// overflow the cast, silently producing a negative size that later code sizes
/// buffers and loops with. A resolution that asks for more cells than this is a
/// mistake by orders of magnitude, not a run anyone wants.
constexpr double kMaxGridCells = 2147483647.0;  // INT_MAX

/// A compact human-readable cell count: "1e+16", not "10000000000000000".
std::string format_cells(double cells) {
    std::ostringstream out;
    out.precision(3);
    out << cells;
    return out.str();
}

/// The north-up grid covering `extent` at `resolution`, its origin snapped
/// outward to a multiple of the resolution (row 0 northernmost).
///
/// The cell counts are derived in double and validated BEFORE the cast to int:
/// at a micrometre resolution over a 100 m extent the quotient is 1e8 per side
/// and 1e16 cells, and casting an unbounded double is undefined behaviour that
/// sails straight into a negative RasterGrid size. Anything above kMaxGridCells
/// is refused here, with the same actionable wording the memory guard uses.
RasterGrid ortho_grid_for(const RasterGrid& extent, double resolution) {
    if (!(resolution > 0.0) || !std::isfinite(resolution)) {
        throw ValueError("BuildOrthomosaic: resolution must be a positive finite number "
                         "(got " +
                         std::to_string(resolution) + " m)");
    }
    const double east =
        extent.origin_x + static_cast<double>(extent.width) * extent.pixel_size_x;
    const double south =
        extent.origin_y - static_cast<double>(extent.height) * extent.pixel_size_y;
    const double origin_x = std::floor(extent.origin_x / resolution) * resolution;
    const double origin_y = std::ceil(extent.origin_y / resolution) * resolution;
    const double span_x = east - origin_x;
    const double span_y = origin_y - south;
    const double cols = std::ceil(span_x / resolution);
    const double rows = std::ceil(span_y / resolution);
    const double cells = cols * rows;

    // NaN fails every comparison, so each quotient is checked for finiteness
    // explicitly: a non-finite extent must not reach the cast either.
    if (!std::isfinite(span_x) || !std::isfinite(span_y) || !std::isfinite(cells) ||
        !(cells <= kMaxGridCells) || !(cols <= kMaxGridCells) || !(rows <= kMaxGridCells)) {
        throw ValueError(
            "BuildOrthomosaic: a resolution of " + std::to_string(resolution) + " m over a " +
            format_cells(span_x) + " x " + format_cells(span_y) + " m extent would need " +
            format_cells(cells) + " cells (the limit is " + format_cells(kMaxGridCells) +
            "); choose a coarser resolution.");
    }

    RasterGrid grid;
    grid.pixel_size_x = resolution;
    grid.pixel_size_y = resolution;
    grid.origin_x = origin_x;
    grid.origin_y = origin_y;
    grid.width = std::max(1, static_cast<int>(cols));
    grid.height = std::max(1, static_cast<int>(rows));
    return grid;
}

/// A plane -> local map sampled on the grid's corner nodes and evaluated by
/// bilinear interpolation, with the vertical carried exactly.
///
/// The projection inverse is a geodesy round trip per point (tens of
/// microseconds); the orthorectifier calls it for every valid cell of every
/// camera. The map is near-rigid (UTM scale, convergence, curvature), so its
/// horizontal part varies almost linearly over a DEM cell and bilinear
/// interpolation of the node values is accurate far below a millimetre at cell
/// centres. The height component is not interpolated: the node records
/// d(local z)/dh, and the query's own height (the DEM sample the orthorectifier
/// just read) is applied exactly, so no vertical error is introduced at all.
///
/// MEMORY. The node count is the grid's corner lattice, i.e. about one node per
/// output cell: at 28 M cells a Vector3d per node alone is 670 MB. The local
/// offsets are therefore stored as float relative to `anchor` (the first node's
/// exact position), which keeps them within the grid's own extent where a
/// float's 24-bit mantissa is far finer than the millimetre this map promises.
struct PlaneToLocalMap {
    int cols = 0;  ///< node columns (grid.width + 1)
    int rows = 0;  ///< node rows (grid.height + 1)
    double x0 = 0.0;
    double y0 = 0.0;
    double dx = 1.0;
    double dy = 1.0;
    Eigen::Vector3d anchor = Eigen::Vector3d::Zero();  ///< exact first-node local
    std::vector<Eigen::Vector3f> local;  ///< cols * rows, relative to `anchor`
    std::vector<float> height;           ///< plane height each node was mapped at
    std::vector<float> vertical;         ///< d(local z)/dh at each node

    Eigen::Vector3d operator()(const Eigen::Vector3d& p) const {
        const double cf =
            std::clamp((p.x() - x0) / dx, 0.0, static_cast<double>(cols - 1));
        const double rf =
            std::clamp((y0 - p.y()) / dy, 0.0, static_cast<double>(rows - 1));
        const int c0 = std::min(static_cast<int>(std::floor(cf)), cols - 2);
        const int r0 = std::min(static_cast<int>(std::floor(rf)), rows - 2);
        const double fx = cf - static_cast<double>(c0);
        const double fy = rf - static_cast<double>(r0);
        const auto index = [this](int col, int row) {
            return static_cast<std::size_t>(row) * static_cast<std::size_t>(cols) +
                   static_cast<std::size_t>(col);
        };
        const std::size_t i00 = index(c0, r0);
        const std::size_t i10 = index(c0 + 1, r0);
        const std::size_t i01 = index(c0, r0 + 1);
        const std::size_t i11 = index(c0 + 1, r0 + 1);
        const double w00 = (1.0 - fx) * (1.0 - fy);
        const double w10 = fx * (1.0 - fy);
        const double w01 = (1.0 - fx) * fy;
        const double w11 = fx * fy;
        const Eigen::Vector3f relative =
            static_cast<float>(w00) * local[i00] + static_cast<float>(w10) * local[i10] +
            static_cast<float>(w01) * local[i01] + static_cast<float>(w11) * local[i11];
        Eigen::Vector3d out = (relative.cast<double>() + anchor);
        // height/vertical are stored as float (see the struct comment): cast them
        // up explicitly rather than let -Wdouble-promotion reject the sum.
        const double node_height = w00 * static_cast<double>(height[i00]) +
                                   w10 * static_cast<double>(height[i10]) +
                                   w01 * static_cast<double>(height[i01]) +
                                   w11 * static_cast<double>(height[i11]);
        const double scale = w00 * static_cast<double>(vertical[i00]) +
                             w10 * static_cast<double>(vertical[i10]) +
                             w01 * static_cast<double>(vertical[i01]) +
                             w11 * static_cast<double>(vertical[i11]);
        out.z() += (p.z() - node_height) * scale;
        return out;
    }
};

}  // namespace

Eigen::Vector3d plane_to_local_anchor(const elevation::SurfaceFrame& frame,
                                     const RasterGrid& grid,
                                     const GeoRaster<float>& heights, float nodata,
                                     double fallback_height) {
    double h = sample_grid(heights, nodata, grid.origin_x, grid.origin_y);
    if (!std::isfinite(h) || h == static_cast<double>(nodata)) {
        h = std::isfinite(fallback_height) ? fallback_height : median_height(heights, nodata);
    }
    if (!std::isfinite(h)) {
        h = 0.0;
    }
    return frame.to_local(Eigen::Vector3d(grid.origin_x, grid.origin_y, h));
}

std::function<Eigen::Vector3d(const Eigen::Vector3d&)> make_plane_to_local(
    const elevation::SurfaceFrame& frame, const RasterGrid& grid,
    const GeoRaster<float>& heights, float nodata, double fallback_height,
    const PlaneToLocalLattice* lattice) {
    if (frame.is_local()) {
        return {};  // identity: the pose already lives in the plane frame
    }

    auto map = std::make_shared<PlaneToLocalMap>();
    map->cols = grid.width + 1;
    map->rows = grid.height + 1;
    map->x0 = grid.origin_x;
    map->y0 = grid.origin_y;
    map->dx = grid.pixel_size_x;
    map->dy = grid.pixel_size_y;
    const std::size_t nodes =
        static_cast<std::size_t>(map->cols) * static_cast<std::size_t>(map->rows);
    map->local.resize(nodes);
    map->height.resize(nodes);
    map->vertical.resize(nodes);
    // Nodes whose cell is nodata fall back to the raster's median valid height:
    // the node is only a control point for the interpolation, and the query
    // height is applied exactly on top.
    double fallback = fallback_height;
    if (!std::isfinite(fallback)) {
        fallback = median_height(heights, nodata);
    }
    if (!std::isfinite(fallback)) {
        fallback = 0.0;
    }

    // The float offsets are relative to this exact node, so their magnitude is
    // the grid's own extent (metres) rather than a UTM ordinate in the millions.
    // Set the anchor before the loop so the first node stores an exact zero.
    //
    // With a shared lattice the anchor is the GLOBAL first node, so a block's
    // offsets are the same numbers the whole-grid map would store (a per-block
    // anchor would differ in the last float bit and make a block's rectification
    // differ from the whole grid's).
    map->anchor = lattice != nullptr
                      ? lattice->anchor
                      : plane_to_local_anchor(frame, grid, heights, nodata, fallback);
    const Eigen::Vector3d anchor = map->anchor;

    // Every node is computed on its own (a DEM read and two geodesy conversions,
    // each thread with its own PROJ context) and written to its own slot, so the
    // rows run in parallel and the map is the same bits for any thread count. A
    // throw cannot leave an OpenMP region: the first one is kept and rethrown.
    std::exception_ptr node_error;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int row = 0; row < map->rows; ++row) {
        try {
        for (int col = 0; col < map->cols; ++col) {
            // Global node coordinates in the shared-lattice case: nodes are named
            // by their integer position on the whole grid, so every block samples
            // exactly the point the whole-grid map sampled there.
            double x = 0.0;
            double y = 0.0;
            if (lattice != nullptr) {
                x = lattice->origin_x +
                    static_cast<double>(lattice->col_offset + col) * map->dx;
                y = lattice->origin_y -
                    static_cast<double>(lattice->row_offset + row) * map->dy;
            } else {
                x = map->x0 + static_cast<double>(col) * map->dx;
                y = map->y0 - static_cast<double>(row) * map->dy;
            }
            double h = sample_grid(heights, nodata, x, y);
            if (!std::isfinite(h) || h == static_cast<double>(nodata)) {
                h = fallback;
            }
            const std::size_t i =
                static_cast<std::size_t>(row) * static_cast<std::size_t>(map->cols) +
                static_cast<std::size_t>(col);
            map->height[i] = static_cast<float>(h);
            const Eigen::Vector3d local = frame.to_local(Eigen::Vector3d(x, y, h));
            map->local[i] = (local - anchor).cast<float>();
            const Eigen::Vector3d up = frame.to_local(Eigen::Vector3d(x, y, h + 1.0));
            map->vertical[i] = static_cast<float>(up.z() - local.z());
        }
        } catch (...) {
#ifdef _OPENMP
#pragma omp critical(ortho_plane_to_local_error)
#endif
            {
                if (!node_error) {
                    node_error = std::current_exception();
                }
            }
        }
    }
    if (node_error) {
        std::rethrow_exception(node_error);
    }

    return [map](const Eigen::Vector3d& p) { return (*map)(p); };
}

namespace {

/// How the per-camera colour model is built, and applied before the seams are
/// chosen. "none" leaves every stored pixel alone; "gain" is one multiplier per
/// camera per channel (gain.hpp); "affine" is a multiplier and an offset per
/// camera per channel (colour_model.hpp), which also removes a contrast
/// difference rather than only a brightness one.
enum class ColourMode { None, Gain, Affine };

/// How the interior holes are completed. Smooth is the natural-neighbour
/// interpolation the product has always used; Texture additionally copies
/// texture from the valid surroundings (exemplar completion). Smooth stays the
/// default so existing projects are byte-identical.
enum class HoleFillMethod { Smooth, Texture };

/// The validated parameter bundle.
struct ResolvedOptions {
    std::string surface = "elevation";
    ortho::Blending blending = ortho::Blending::Mosaic;
    bool fill_holes = true;
    HoleFillMethod hole_fill_method = HoleFillMethod::Smooth;
    bool refine_seamlines = true;
    bool ghosting_filter = false;
    /// Opt-in: run the mosaic blend's pyramids on the GPU (default off).
    bool gpu_blend = false;
    /// Opt-in seam costs (both default off, so the product is unchanged).
    double seam_gradient_weight = 0.0;  ///< weight of the gradient-matching term
    int seam_min_region = 0;            ///< merge seam regions smaller than this (cells)
    ColourMode colour = ColourMode::None;
    double resolution = 0.0;  ///< 0 = automatic
    int projection = 0;
    /// The requested output CRS, as the DTO the parameter produced.
    /// Unset = the DEM's own CRS.
    CRS crs;
    /// Internal A/B switch for the label-first path (see the block loop). True
    /// (the default) chooses seams at a coarse level and rectifies each camera
    /// at full resolution only near its own region; false is the previous
    /// "rectify every camera over the whole window, then assign_seams" path.
    /// Not documented to users; tests set it to compare the two.
    bool label_first = true;
    /// Seam editing (opt-in; all off by default, which leaves the product
    /// byte-identical). `seamlines_layer` names a shape layer whose hand-drawn
    /// shapes are hard seam constraints; `seamlines_base` (an orthomosaic asset
    /// id, -1 = none) turns the run into a LOCAL edit of that orthomosaic: seams
    /// farther than `seamlines_edit_radius` cells from every constraint keep the
    /// base's labels, and blocks that no constraint reaches are copied from it.
    std::string seamlines_layer;
    std::int32_t seamlines_base = -1;
    int seamlines_edit_radius = 16;
    /// Update mode (only meaningful with `seamlines_base`): camera ids that
    /// changed since the base was built (re-aligned, newly enabled). A block a
    /// changed camera reaches, or whose base labels name a changed or no longer
    /// usable camera, is re-solved instead of copied from the base.
    std::vector<std::int32_t> update_cameras;
    /// The constraints of `seamlines_layer` only mark WHERE the seams may move
    /// (the edit zone); they are not enforced. Used to undo an edit.
    bool seamlines_release = false;
    /// Pull seams onto DEM discontinuities (roof borders, walls).
    bool seam_roof_edges = false;
    /// Straighten building tops in the working DEM copy before rectifying.
    bool roof_edge_interpolation = false;
    double roof_gradient_threshold = 0.5;
    /// True when visibility = "mesh": the chunk's mesh also occludes.
    bool mesh_visibility = false;
    /// Opt-in multiband: also rectify and blend every band of a multiband TIFF
    /// source, storing 16-bit bands on the orthomosaic. Off by default, so an
    /// ordinary run is byte-identical.
    bool multiband = false;
    /// "auto" | "off" | "on": keep the assembled RGBA in an on-disk tiled store
    /// instead of one grid-sized buffer. See BuildOrthomosaicTask.
    std::string out_of_core = "auto";
    /// The block side (cells) a store-backed run uses when the memory plan
    /// alone would process the grid in one piece: 0 picks the largest
    /// power-of-two side that fits (up to one block over the grid), an explicit
    /// multiple of 64 in [64, 4096] forces that side.
    int band_rows = 0;
    /// resume: keep an out-of-core run's store, its seam labels and a progress file in a
    /// resumable folder (see Checkpoint). Ignored when the run is not store-backed.
    bool resume = false;
    std::uint64_t params_hash = 0;
};

/// Parse the `color_correction` choice. The parameter used to be a Bool; a
/// project saved by that version records "true"/"false", so those two spellings
/// are still accepted here and mean what they meant then (an old `true` ran the
/// gain solve, and now names it explicitly). Returns None and does not throw on
/// an unknown word.
ColourMode parse_colour_mode(const std::string& text) {
    // "0"/"1" are the spellings the previous Bool written to a project file can
    // carry (the old parser accepted them), so they mean exactly "false"/"true".
    if (text == "none" || text == "false" || text == "0" || text.empty()) {
        return ColourMode::None;
    }
    if (text == "gain" || text == "true" || text == "1") {
        return ColourMode::Gain;
    }
    if (text == "affine") {
        return ColourMode::Affine;
    }
    return ColourMode::None;
}

ResolvedOptions resolve_options(const Params& params) {
    ResolvedOptions options;
    options.surface = params.get_string("surface_data");
    if (options.surface != "elevation" && options.surface != "model" &&
        options.surface != "point_cloud") {
        throw ValueError("BuildOrthomosaic: surface_data must be \"elevation\", \"model\" or "
                         "\"point_cloud\" (got \"" +
                         options.surface + "\")");
    }
    // parse_blending() raises ValueError for any other text, which is the
    // contract the task inherits.
    options.blending = ortho::parse_blending(params.get_string("blending_mode"));
    options.fill_holes = params.get_bool("fill_holes");
    const std::string hole_method = params.get_string("hole_fill_method");
    if (hole_method == "smooth") {
        options.hole_fill_method = HoleFillMethod::Smooth;
    } else if (hole_method == "texture") {
        options.hole_fill_method = HoleFillMethod::Texture;
    } else {
        throw ValueError("BuildOrthomosaic: hole_fill_method must be \"smooth\" or \"texture\" "
                         "(got \"" +
                         hole_method + "\")");
    }
    options.refine_seamlines = params.get_bool("refine_seamlines");
    options.ghosting_filter = params.get_bool("ghosting_filter");
    options.gpu_blend = params.get_bool("gpu_blend");
    options.multiband = params.get_bool("multiband");
    options.seam_gradient_weight = params.get_float("seam_gradient_weight");
    if (!std::isfinite(options.seam_gradient_weight) || options.seam_gradient_weight < 0.0) {
        throw ValueError("BuildOrthomosaic: seam_gradient_weight must be a finite value >= 0");
    }
    const std::int64_t min_region = params.get_int("seam_min_region");
    if (min_region < 0) {
        throw ValueError("BuildOrthomosaic: seam_min_region must be >= 0");
    }
    const std::int64_t int_max = std::numeric_limits<int>::max();
    const std::int64_t capped = std::min<std::int64_t>(min_region, int_max);
    options.seam_min_region = static_cast<int>(capped);
    const std::string colour = params.get_string("color_correction");
    options.colour = parse_colour_mode(colour);
    if (options.colour == ColourMode::None && colour != "none" && colour != "false" &&
        colour != "0" && !colour.empty()) {
        throw ValueError("BuildOrthomosaic: color_correction must be \"none\", \"gain\" or "
                         "\"affine\" (got \"" +
                         colour + "\")");
    }
    options.resolution = params.get_float("resolution");
    if (options.resolution < 0.0) {
        throw ValueError(
            "BuildOrthomosaic: resolution must be >= 0 (0 selects an automatic value)");
    }
    options.projection = static_cast<int>(params.get_int("projection"));
    if (options.projection < 0) {
        throw ValueError("BuildOrthomosaic: projection must be an EPSG code >= 0");
    }
    // `projection` (Int EPSG, retained) and `crs` (String, new) must agree when
    // both are set. An unset request builds in the DEM's CRS; a DIFFERENT one
    // reprojects the surface once and builds the mosaic in the requested CRS.
    const std::string crs_text = params.get_string("crs");
    if (!crs_text.empty()) {
        options.crs = elevation::parse_crs_param(crs_text);
        if (options.projection != 0 && options.crs.is_set() &&
            options.crs.epsg != options.projection) {
            throw ValueError(
                "BuildOrthomosaic: projection (" + std::to_string(options.projection) +
                ") and crs (\"" + crs_text +
                "\") name different coordinate systems; pass only one");
        }
    } else if (options.projection != 0) {
        options.crs = elevation::parse_crs_param("EPSG:" + std::to_string(options.projection));
    }
    // Internal A/B switch, not documented to users. Absent means the default
    // (label-first on); a test sets it to false to run the previous path.
    if (params.declares("label_first")) {
        options.label_first = params.get_bool("label_first");
    }
    options.seamlines_layer = params.get_string("seamlines_layer");
    const std::int64_t base_id = params.get_int("seamlines_base");
    if (base_id >= 0 && options.seamlines_layer.empty()) {
        throw ValueError("BuildOrthomosaic: seamlines_base needs seamlines_layer (the shapes "
                         "that say what to edit)");
    }
    if (base_id > std::numeric_limits<std::int32_t>::max()) {
        throw ValueError("BuildOrthomosaic: seamlines_base is out of range");
    }
    options.seamlines_base = base_id < 0 ? std::int32_t{-1} : static_cast<std::int32_t>(base_id);
    const std::int64_t edit_radius = params.get_int("seamlines_edit_radius");
    if (edit_radius < 0 || edit_radius > 4096) {
        throw ValueError("BuildOrthomosaic: seamlines_edit_radius must be 0..4096 cells");
    }
    options.seamlines_edit_radius = static_cast<int>(edit_radius);
    for (const std::string& text : params.get_string_list("update_cameras")) {
        std::size_t used = 0;
        long long value = -1;
        try {
            value = std::stoll(text, &used);
        } catch (const std::exception&) {
            used = 0;
        }
        if (used == 0 || used != text.size() || value < 0 ||
            value > std::numeric_limits<std::int32_t>::max()) {
            throw ValueError("BuildOrthomosaic: update_cameras entry \"" + text +
                             "\" is not a camera id");
        }
        options.update_cameras.push_back(static_cast<std::int32_t>(value));
    }
    options.seamlines_release = params.get_bool("seamlines_release");
    if (!options.update_cameras.empty() && options.seamlines_base < 0) {
        throw ValueError("BuildOrthomosaic: update_cameras needs seamlines_base (the "
                         "orthomosaic being updated)");
    }
    options.seam_roof_edges = params.get_bool("seam_roof_edges");
    options.roof_edge_interpolation = params.get_bool("roof_edge_interpolation");
    options.roof_gradient_threshold = params.get_float("roof_gradient_threshold");
    if (!std::isfinite(options.roof_gradient_threshold) || options.roof_gradient_threshold < 0.0) {
        throw ValueError("BuildOrthomosaic: roof_gradient_threshold must be a finite value >= 0");
    }
    const std::string visibility = params.get_string("visibility");
    if (visibility != "surface" && visibility != "mesh") {
        throw ValueError("BuildOrthomosaic: visibility must be \"surface\" or \"mesh\" (got \"" +
                         visibility + "\")");
    }
    options.mesh_visibility = visibility == "mesh";
    options.out_of_core = params.get_string("out_of_core");
    if (options.out_of_core != "auto" && options.out_of_core != "off" &&
        options.out_of_core != "on") {
        throw ValueError("BuildOrthomosaic: out_of_core must be \"auto\", \"off\" or \"on\" "
                         "(got \"" +
                         options.out_of_core + "\")");
    }
    const std::int64_t band_rows = params.get_int("band_rows");
    if (band_rows != 0 && (band_rows < 64 || band_rows > 4096 || band_rows % 64 != 0)) {
        throw ValueError(
            "BuildOrthomosaic: band_rows must be 0 or a multiple of 64 within [64, 4096]");
    }
    options.band_rows = static_cast<int>(band_rows);
    options.resume = params.get_bool("resume");
    options.params_hash = params_fingerprint(params);
    return options;
}

// -- label-first helpers -----------------------------------------------------
//
// The label-first path chooses which camera covers each area at a COARSE level
// first, then rectifies each camera at full resolution only near the area it was
// chosen for. The previous path rectified every camera touching a block over the
// whole block window (block + margin), which on a large flight is tens of
// millions of camera-cells per block for a result that uses one camera per cell.
//
// The helpers below are the pieces the block loop composes; they are free
// functions so the single-piece and blocked paths share exactly one
// implementation.

/// The coarse grid a block window is labelled on: cell = `stride` x the fine
/// cell, the same origin as the window, dims ceil(w/stride) x ceil(h/stride).
/// Coarse cell (c, r) is centred on the centre of the fine SxS group that starts
/// at fine cell (c*stride, r*stride), so its centre is the fine cell centre of
/// (c*stride + (stride-1)/2, ...) only when stride is odd; for the even stride
/// used here the coarse centre is the group's geometric centre, which is what
/// the coarse rectification samples.
RasterGrid coarse_grid_for(const RasterGrid& window, int stride) {
    RasterGrid coarse;
    coarse.pixel_size_x = window.pixel_size_x * static_cast<double>(stride);
    coarse.pixel_size_y = window.pixel_size_y * static_cast<double>(stride);
    coarse.origin_x = window.origin_x;
    coarse.origin_y = window.origin_y;
    coarse.width = (window.width + stride - 1) / stride;
    coarse.height = (window.height + stride - 1) / stride;
    return coarse;
}

/// The coarse seed/frozen for a block, built from the fine seed/frozen by taking,
/// for each coarse cell, the fine value at its centre cell. A coarse cell is
/// frozen only when its centre fine cell is frozen; its seed is that cell's
/// label. Empty inputs give empty outputs (the first block has nothing to
/// inherit).
void coarse_pins_from_fine(const std::vector<std::int32_t>& fine_seed,
                           const std::vector<std::uint8_t>& fine_frozen, int fine_width,
                           int fine_height, int stride, std::vector<std::int32_t>& coarse_seed,
                           std::vector<std::uint8_t>& coarse_frozen) {
    coarse_seed.clear();
    coarse_frozen.clear();
    if (fine_seed.empty() || fine_frozen.empty()) {
        return;
    }
    const int cw = (fine_width + stride - 1) / stride;
    const int ch = (fine_height + stride - 1) / stride;
    coarse_seed.assign(static_cast<std::size_t>(cw) * static_cast<std::size_t>(ch), -1);
    coarse_frozen.assign(static_cast<std::size_t>(cw) * static_cast<std::size_t>(ch), 0);
    for (int cr = 0; cr < ch; ++cr) {
        for (int cc = 0; cc < cw; ++cc) {
            // The centre fine cell of the coarse cell's SxS group, clamped to the
            // window (the last group can be short at the right/bottom edge).
            const int fc = std::min(fine_width - 1, cc * stride + stride / 2);
            const int fr = std::min(fine_height - 1, cr * stride + stride / 2);
            const std::size_t fine_cell =
                static_cast<std::size_t>(fr) * static_cast<std::size_t>(fine_width) +
                static_cast<std::size_t>(fc);
            const std::size_t coarse_cell =
                static_cast<std::size_t>(cr) * static_cast<std::size_t>(cw) +
                static_cast<std::size_t>(cc);
            coarse_seed[coarse_cell] = fine_seed[fine_cell];
            coarse_frozen[coarse_cell] = fine_frozen[fine_cell];
        }
    }
}

/// Upsample coarse labels to the fine window by nearest: fine cell (x, y) takes
/// coarse (x/stride, y/stride). A coarse label that the fine tile set does not
/// cover at the fine cell is left as-is here; refine_seams() repairs it.
std::vector<std::int32_t> upsample_labels(const std::vector<std::int32_t>& coarse, int coarse_w,
                                          int coarse_h, int fine_width, int fine_height,
                                          int stride) {
    std::vector<std::int32_t> fine(static_cast<std::size_t>(fine_width) *
                                       static_cast<std::size_t>(fine_height),
                                   -1);
    if (coarse.empty()) {
        return fine;
    }
    for (int row = 0; row < fine_height; ++row) {
        const int cr = std::min(coarse_h - 1, row / stride);
        for (int col = 0; col < fine_width; ++col) {
            const int cc = std::min(coarse_w - 1, col / stride);
            fine[static_cast<std::size_t>(row) * static_cast<std::size_t>(fine_width) +
                 static_cast<std::size_t>(col)] =
                coarse[static_cast<std::size_t>(cr) * static_cast<std::size_t>(coarse_w) +
                       static_cast<std::size_t>(cc)];
        }
    }
    return fine;
}

/// The fine-region bounding box for one camera, in WINDOW cells, or an empty box
/// when the camera is needed nowhere.
///
/// The region is (cells labelled k) union (fine cells frozen to k), dilated by
/// `dilation` cells, clamped to the window. A camera labelled nowhere and frozen
/// nowhere is not rectified at fine at all.
///
/// WHY THE DILATION. The blend's contribution of a tile reaches
/// `pyramid_support_cells(levels)` cells beyond its label region (the multiband
/// spline's 5-tap blurs down the pyramid), and its Laplacian there reads another
/// support of colour. With the labels fixed, the blend output over the whole
/// window equals rectifying the whole window, provided every tile that labels a
/// cell has valid colour out to that reach. The dilation is therefore
/// 2 * support + 16 (the block margin's own slack) + 2 * stride: the two
/// supports cover the blend's read and the fill growth, the 16 is the same slack
/// the block margin carries, and the 2 * stride covers the coarse-to-fine
/// quantisation (a coarse label can be up to `stride` cells off the fine seam)
/// and the polish.
struct FineRegion {
    int x0 = 0;
    int y0 = 0;
    int x1 = 0;  ///< exclusive
    int y1 = 0;  ///< exclusive
    bool empty() const { return x1 <= x0 || y1 <= y0; }
};

FineRegion fine_region_for(int tile_index, std::int32_t camera_id,
                           const std::vector<std::int32_t>& fine_labels,
                           const std::vector<std::int32_t>& fine_seed,
                           const std::vector<std::uint8_t>& fine_frozen, int width, int height,
                           int dilation) {
    int min_col = width;
    int min_row = height;
    int max_col = -1;
    int max_row = -1;
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            const std::size_t cell =
                static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
                static_cast<std::size_t>(col);
            const bool labelled = fine_labels[cell] == tile_index;
            // `fine_seed` still carries CAMERA IDS at this point (the tile-index
            // resolution runs after rectification), so the frozen test compares
            // against the camera id, not the tile index.
            const bool frozen =
                !fine_frozen.empty() && fine_frozen[cell] != 0 && fine_seed[cell] == camera_id;
            if (!labelled && !frozen) {
                continue;
            }
            min_col = std::min(min_col, col);
            max_col = std::max(max_col, col);
            min_row = std::min(min_row, row);
            max_row = std::max(max_row, row);
        }
    }
    FineRegion region;
    if (max_col < min_col || max_row < min_row) {
        return region;  // needed nowhere
    }
    region.x0 = std::max(0, min_col - dilation);
    region.y0 = std::max(0, min_row - dilation);
    region.x1 = std::min(width, max_col + dilation + 1);
    region.y1 = std::min(height, max_row + dilation + 1);
    return region;
}

/// The square (Chebyshev) dilation of a byte mask by `radius` cells: a cell is set
/// when any cell within `radius` of it, in both axes, is. Two box passes over
/// running counts, so the cost does not depend on the radius.
std::vector<std::uint8_t> dilate_square(const std::vector<std::uint8_t>& mask, int width,
                                        int height, int radius) {
    const std::size_t w = static_cast<std::size_t>(width);
    const std::size_t h = static_cast<std::size_t>(height);
    std::vector<std::uint8_t> out(mask.size(), 0);
    if (radius <= 0) {
        out = mask;
        return out;
    }
    std::vector<std::int32_t> prefix(std::max(w, h) + 1, 0);
    std::vector<std::uint8_t> horizontal(mask.size(), 0);
    for (std::size_t row = 0; row < h; ++row) {
        for (std::size_t col = 0; col < w; ++col) {
            prefix[col + 1] = prefix[col] + (mask[row * w + col] != 0 ? 1 : 0);
        }
        for (std::size_t col = 0; col < w; ++col) {
            const std::size_t lo = col >= static_cast<std::size_t>(radius)
                                       ? col - static_cast<std::size_t>(radius)
                                       : 0;
            const std::size_t hi = std::min(w, col + static_cast<std::size_t>(radius) + 1);
            horizontal[row * w + col] = prefix[hi] - prefix[lo] > 0 ? 1 : 0;
        }
    }
    for (std::size_t col = 0; col < w; ++col) {
        for (std::size_t row = 0; row < h; ++row) {
            prefix[row + 1] = prefix[row] + (horizontal[row * w + col] != 0 ? 1 : 0);
        }
        for (std::size_t row = 0; row < h; ++row) {
            const std::size_t lo = row >= static_cast<std::size_t>(radius)
                                       ? row - static_cast<std::size_t>(radius)
                                       : 0;
            const std::size_t hi = std::min(h, row + static_cast<std::size_t>(radius) + 1);
            out[row * w + col] = prefix[hi] - prefix[lo] > 0 ? 1 : 0;
        }
    }
    return out;
}

/// Resolve a camera-id pin field to tile indices for one tile set, dropping a
/// pin whose camera is not in `block_cameras` or whose tile does not cover the
/// cell. `seed` holds camera ids on entry and tile indices on exit; `frozen` is
/// cleared where a pin is dropped. A camera id of -1 (a decided "no camera"
/// pin) stays -1. This is the same rule assign_seams() applies to a pinned
/// label, done here so the caller can decide which cameras to rectify first.
void resolve_camera_pins(std::vector<std::int32_t>& seed, std::vector<std::uint8_t>& frozen,
                         const std::vector<std::size_t>& block_cameras,
                         const std::unordered_map<std::int32_t, std::size_t>& camera_slot,
                         const std::vector<ortho::OrthoTile>& tiles, int width) {
    for (std::size_t wc = 0; wc < frozen.size(); ++wc) {
        if (frozen[wc] == 0) {
            continue;
        }
        const std::int32_t camera_id = seed[wc];
        if (camera_id < 0) {
            seed[wc] = -1;  // a decided "no camera" pin stays -1
            continue;
        }
        const auto it = camera_slot.find(camera_id);
        if (it == camera_slot.end()) {
            frozen[wc] = 0;
            seed[wc] = -1;
            continue;
        }
        const auto tile_it = std::find(block_cameras.begin(), block_cameras.end(), it->second);
        if (tile_it == block_cameras.end()) {
            frozen[wc] = 0;
            seed[wc] = -1;
            continue;
        }
        const std::int32_t tile_index =
            static_cast<std::int32_t>(std::distance(block_cameras.begin(), tile_it));
        const int col = static_cast<int>(wc % static_cast<std::size_t>(width));
        const int row = static_cast<int>(wc / static_cast<std::size_t>(width));
        const ortho::OrthoTile& tile = tiles[static_cast<std::size_t>(tile_index)];
        if (!tile.contains(col, row) || tile.valid[tile.index(col, row)] == 0) {
            frozen[wc] = 0;
            seed[wc] = -1;
            continue;
        }
        seed[wc] = tile_index;
    }
}

/// One enabled camera with a pose and a linked photograph. The photograph
/// itself is NOT held here: decoding every frame up front costs
/// cameras x image bytes (36 photos of 60 MP are ~6 GB), so the task decodes one
/// inside the rectify loop and releases it before the next.
struct CameraEntry {
    std::int32_t camera_id = -1;
    Calibration calibration;
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
    Eigen::Vector3d centre_local = Eigen::Vector3d::Zero();
    std::string image_path;  ///< resolved absolute path to the photograph
    /// Film geometry, so the decode can resample a scanned film.
    FilmSettings film;
    std::optional<Eigen::Matrix3d> film_transform;
    /// The stored sample the DISPLAY image is decoded from, or -1 for the
    /// historical whole-image decode. Set to 0 for a multiband TIFF source,
    /// whose whole-image decode the 8-bit path rejects (more than four
    /// samples); the display mosaic then shows band 0 as grey while the bands
    /// carry the real data.
    int display_channel = -1;
};

/// Collect every enabled camera that has a pose and a linked image (the paths
/// only: see CameraEntry). A camera without a linked frame is skipped (nothing
/// to sample); one that advertises a pose but has no sensor is a hard error, as
/// in BuildTexture.
std::vector<CameraEntry> collect_cameras(const Document& document, const Chunk& chunk) {
    std::unordered_map<std::int32_t, const Frame*> frame_of;
    for (const auto& frame : chunk.frames()) {
        if (frame->camera_id() >= 0) {
            frame_of.emplace(frame->camera_id(), frame.get());
        }
    }

    std::vector<CameraEntry> entries;
    for (const Camera& camera : chunk.cameras()) {
        if (!camera.enabled) {
            continue;
        }
        const auto frame_it = frame_of.find(camera.id);
        if (frame_it == frame_of.end()) {
            continue;  // no photograph: nothing to rectify
        }
        if (camera.sensor_id < 0 ||
            camera.sensor_id >= static_cast<std::int32_t>(chunk.sensors().size())) {
            throw ValueError("BuildOrthomosaic: camera " + std::to_string(camera.id) +
                             " has no sensor");
        }
        const Sensor& sensor = effective_sensor(chunk, camera);
        if (sensor.film.enabled && !camera.film_transform.has_value()) {
            throw Error("BuildOrthomosaic: camera " + std::to_string(camera.id) +
                        " is a film camera without a film transform; run "
                        "DetectFiducials first");
        }
        if (sensor.film.enabled && !film_geometry_complete(sensor.film)) {
            throw Error("BuildOrthomosaic: camera " + std::to_string(camera.id) +
                        " has no film-normalised geometry; run "
                        "CalibrateFiducials with a resolution first");
        }
        CameraEntry entry;
        entry.camera_id = camera.id;
        entry.calibration = sensor_pipeline_calibration(sensor);
        entry.film = sensor.film;
        entry.film_transform = camera.film_transform;
        entry.R = camera.pose.block<3, 3>(0, 0);
        entry.t = camera.pose.block<3, 1>(0, 3);
        entry.centre_local = -entry.R.transpose() * entry.t;
        entry.image_path = resolve_frame_path(document, frame_it->second->path()).string();
        entries.push_back(std::move(entry));
    }
    return entries;
}

// -- per-stage memory model ------------------------------------------------
//
// Everything below is bytes PER OUTPUT CELL. The stages run one after another,
// so the peak is the largest stage, never the sum of unrelated stages. Only
// what is genuinely resident in each stage is counted there.

/// Resident throughout every stage once `initialize` finishes:
///   * the output grid's seam labels, int32            = 4
///   * the plane->local node map, (grid+1)^2 nodes of float3 + 2 floats,
///     i.e. 20 B/node ~ 20 B/cell (georeferenced chunks only)
constexpr double kBytesPerCellGridLabels = 4.0;
constexpr double kBytesPerNodeMap = 20.0;

/// The ASSEMBLED output's seam labels are a RunLengthLabels, not a dense int32
/// vector: the seam labels are piecewise constant over large regions, so a row
/// holds a few dozen to a few hundred runs. A run is 8 B (u32 end + i32 label)
/// plus the per-row vector's overhead; with the 0.30 smoothness cost the seams
/// give runs of dozens of cells, so the amortised cost is well under 1 B/cell.
/// 0.5 B/cell is a conservative allowance (16 B per run incl. vector overhead,
/// i.e. one run per 32 cells). This is used ONLY for the assembled output's
/// labels; the per-window seam/blend label buffers stay dense at 4 B/cell.
constexpr double kBytesPerCellAssembledLabels = 0.5;

/// What a store-backed run holds beyond the window stages and labels, all of it
/// accounted for: the output store's tile cache (16 MiB), one block's staged RGBA
/// interior (up to 64 MiB) and the tile codec's buffers (32 MiB).
constexpr double kStoreOutputReserveBytes = 112.0 * 1024.0 * 1024.0;

/// Working planes per camera per window cell, beyond the 8 B rectified tile the
/// window model already counts: the coarse-level tiles (2.6 B), the label-first
/// fine-region masks and the blend's per-tile mask, Gaussian and Laplacian planes
/// (about 14 B), plus the allocator's retention of them. CALIBRATED: the 8200x8200,
/// 16-camera build peaked at 500-550 MB with 512-cell blocks whose busiest window
/// is reached by 6 cameras (the window model alone, with its 4-camera tile term,
/// gives 0.33 GB), and the residual divided by cameras x window cells is about
/// 24-30 B (30 keeps the measured/predicted ratio under 1.15 on both block sizes). It scales with the camera count of the busiest window, not with the
/// output size. OrthoTiled.MemoryByBlockSize confirms it against forced
/// 256-cell blocks.
constexpr double kStoreBytesPerCameraWindowCell = 30.0;

/// The share of the memory budget a store-backed plan may predict to, so the
/// model's run-to-run error (about 5%) does not carry a run over the budget.
constexpr double kStoreModelMargin = 0.9;

/// Rectify stage. Tiles are cropped to their footprints, so this stage's cost
/// is a footprint area plus one decoded photograph; only the grid labels are
/// full-grid (and they are not allocated yet at that point).
///
/// Seam stage, full-grid part (`assign_seams` fine level):
///   * labels int32 (the caller's, counted above)                = -
///   * `best` double                                             = 8
///   * `any_valid` u8                                            = 1
///   * `valid_count` int32 (the lone-camera deviant exemption)   = 4
///   * the two checkerboard parity lists, size_t per cell        = 8
///   * the alpha-expansion graph (see kSeamGraphBytesPerNode)
constexpr double kBytesPerCellSeamField = 8.0 + 1.0 + 4.0 + 8.0;

/// Blend stage, full-grid part (`ortho::blend`, Mosaic):
///   * out.rgb u8x3                                              = 3
///   * out.valid u8                                              = 1
///   * out.labels int32 (a copy of the caller's labels)           = 4
///   * the three per-channel accumulator pyramids, sum(1/4^k) of
///     a float plane, i.e. 3 * 4 / (1 - 1/4)                      = 16
///   * one tile's Gaussian/Laplacian/mask planes at the same
///     geometric series, about 3 planes at ~1.33 * 4 B            = 16
///   * the coverage pyramid (one more float plane series)         = 5.33
///   * the collapse's resize/up sources, another ~2 planes        = 11
///   * `scratch_mask` u8                                          = 1
constexpr double kBytesPerCellBlend = 3.0 + 1.0 + 4.0 + 16.0 + 16.0 + 5.33 + 11.0 + 1.0;

/// Finalize stage, full-grid part. The old code built `result.raster` (RGBA
/// u8 = 4 B/cell) while the blend mosaic (rgb+valid+labels = 8 B/cell) was
/// still alive, then `fill_holes` ran one channel at a time:
///   * result RGBA u8                                            = 4
///   * mosaic rgb u8x3 + valid u8 + labels int32                 = 8
///   * fill_holes per channel: float values (4) + u8 mask (1)
///     + NearestSites distance float (4) + site int32 (4)
///     + blocked u8 (1) + fill u8 (1) + result float (4)
///     + is_source u8 (1) + one band of Sibson accumulators
///       (bounded by kSibsonBandBudgetBytes, well under 1 B/cell
///       for any grid large enough to be interesting)              ~21
constexpr double kBytesPerCellFinalize = 4.0 + 8.0 + 21.0;

/// Seam stage's extra: the push-relabel graph `expand_alpha` builds for ONE
/// alpha move (`MaxFlow` in seamlines.cpp).
///
/// Nodes are the cells not already carrying alpha, i.e. up to one node per
/// cell of the level being solved, plus source and sink. Per node, from the
/// members' actual element types:
///   head_    int     4
///   height_  int     4
///   current_ int     4
///   excess_  double  8
///   seen_    char    1
///                                                          = 21
/// Edges: `add_edge` pushes two directed entries, so one graph edge is 2 x
/// (to_ int 4 + cap_ double 8 + next_ int 4) = 32 B. Each cell contributes two
/// unary edges (to alpha / keep) plus at most two pair edges shared with its
/// right and lower neighbours; the pair term emits one directed edge for the
/// shifted constant, one for `q keeps` and one for `q -> p`, so 3 + at most 2 =
/// 5 edges per cell in the worst case. 5 x 32 = 160.
///
/// `node` (int per cell, the cell -> node map) is another 4.
/// `source_side` (char per node) and its DFS stack (int per node) are alive
/// with the graph after the flow, another 1 + 4.
///
/// 21 + 160 + 4 + 5 = 190 B per NODE. The edge vectors are NOT reserved (their
/// final size depends on how many cells already carry alpha), so a 1.5x factor
/// covers the reallocation transient while the old and the new buffer are both
/// alive: 285 B per node.
///
/// WHERE IT RUNS. `assign_seams` calls alpha_expansion on its COARSE pyramid
/// levels (default coarse_levels = 2, i.e. 2x and 4x, so 1/4 and 1/16 of the
/// fine cells); the full-resolution grid is finished by the ICM polish, which
/// allocates no graph. The seam stage's graph therefore peaks at the 2x level.
/// A ghosting run also solves the FULL-resolution grid, but only over the
/// marked cells' bounding box grown by 32 cells. That box is data-dependent, so
/// the estimate keeps the worst case (the whole grid) whenever ghosting is on.
constexpr double kSeamGraphBytesPerNode = 1.5 * (21.0 + 5.0 * 32.0 + 4.0 + 5.0);
/// The coarsest-so-fine level alpha_expansion actually solves: the 2x level.
constexpr double kSeamGraphCellFraction = 0.25;

/// Bytes per camera footprint cell in a rectified tile (rgb u8x3 + valid u8 +
/// score float).
constexpr double kBytesPerTileCell = 8.0;/// A coarse seamline pyramid level holds its tiles at 1/factor^2 of the fine
/// area; the two configured levels (2x and 4x) therefore add 1/4 + 1/16 of the
/// footprint. The coarse levels also build their own Field (best/any_valid/
/// parity at the coarse cell count) and their own label vector.
constexpr double kCoarseFootprintFraction = 0.25 + 0.0625;
constexpr double kCoarseFieldBytesPerCell = kBytesPerCellSeamField + kBytesPerCellGridLabels;

/// detect_ghosts' per-tile residency (ghosting.hpp / ghosting.cpp): the mask
/// itself (1 byte) is alive across the whole call, and the morphology output
/// plane (1) or the component BFS `seen` plane (1) lives beside it -- the two
/// transients peak in sequence, so 2 more bytes covers them. The seam's coarse
/// pyramid levels build their own downsampled mask copy, counted with the same
/// coarse fraction as the tiles.
constexpr double kBytesPerGhostMaskCell = 3.0;

/// Per-stage full-grid byte totals.
struct StageBytes {
    double rectify = 0.0;
    double seams = 0.0;
    double blend = 0.0;
    double finalize = 0.0;
};

/// The peak memory BuildOrthomosaic needs, in bytes.
///
/// `footprint_cells` is the summed area of every camera's tile crop box (the
/// rectified-tile cost); it is predicted from camera_footprint_bounds() before
/// any tile is allocated. `has_node_map` adds the plane->local map, which is
/// built first and lives until the task ends.
///
/// The formula, stage by stage (each stage's residency is what is listed in
/// its comment above; the peak is their maximum, not their sum):
///
///   rectify  = tiles (footprint, +coarse levels) + ONE decoded photograph
///   seams    = labels + node map + seam field + seam graph
///              + tiles (resident: the coarse levels read them) + coarse field
///   blend    = labels + node map + blend planes + tiles (read per cell)
///   finalize = labels + node map + result RGBA + live mosaic + fill_holes
///
/// The decoded photograph exists only inside the rectify loop, so it is counted
/// there and nowhere else: it is released before the seam stage starts.
double estimate_peak_bytes(std::uint64_t cells, double footprint_cells, bool has_node_map,
                           double photo_cells, bool ghosting = false,
                           bool seam_merge = false) {
    const double grid = static_cast<double>(cells);
    const double node_map = has_node_map ? grid * kBytesPerNodeMap : 0.0;
    // The tile set is resident through rectify, seams and blend.
    const double tiles =
        footprint_cells * kBytesPerTileCell * (1.0 + kCoarseFootprintFraction);
    // The ghosting masks are 1 byte per tile footprint cell, alive from the
    // rectified tiles through the seam stage; the seam pyramid keeps a coarse
    // OR of each mask at the same 1/4 + 1/16 fraction as the coarse tiles.
    const double ghost_masks = ghosting
                                   ? footprint_cells * kBytesPerGhostMaskCell *
                                         (1.0 + kCoarseFootprintFraction)
                                   : 0.0;
    // One decoded photograph, 3 channels of u8, is resident while its tile is
    // built. The image is dropped before the next camera decodes.
    const double photo = photo_cells * 3.0;

    StageBytes stages;
    stages.rectify = tiles + photo;
    // The seam stage carries the tiles (its coarse levels read them), the fine
    // Field (best/any_valid/parity) and the push-relabel graph for the 2x
    // level's alpha moves. Both coarse levels add their own Field and labels at
    // 1/4 and 1/16 of the fine cell count.
    const double coarse = grid * kCoarseFieldBytesPerCell * (1.0 / 4.0 + 1.0 / 16.0);
    // A ghosting run also solves the FULL-resolution grid with alpha expansion
    // (bounded to the marked cells' neighbourhood, but the planner keeps the
    // whole-grid worst case), so its graph is the whole grid rather than the 2x
    // level's quarter.
    const double seam_graph =
        grid * kSeamGraphBytesPerNode * (ghosting ? 1.0 : kSeamGraphCellFraction);
    // filter_label_speckles runs on the full grid after the seams and holds a
    // flattened deviant plane plus its 2-cell dilation while it works. Either
    // pass (ghosting or the small-region merge) needs the same scratch.
    const double speckle_scratch = (ghosting || seam_merge) ? grid * 2.0 : 0.0;
    stages.seams = grid * kBytesPerCellGridLabels + node_map +
                   grid * kBytesPerCellSeamField + seam_graph + tiles + coarse +
                   ghost_masks + speckle_scratch;
    stages.blend = grid * kBytesPerCellGridLabels + node_map + grid * kBytesPerCellBlend +
                   tiles + ghost_masks;
    stages.finalize =
        grid * kBytesPerCellGridLabels + node_map + grid * kBytesPerCellFinalize;
    return std::max(std::max(stages.rectify, stages.seams),
                    std::max(stages.blend, stages.finalize));
}

/// The largest block side the plan considers (cells).
constexpr int kMaxBlockCells = 4096;
/// The smallest block side the plan considers (cells). Below this the
/// per-block overhead (margin, one photograph, the seam field's fixed cost)
/// dominates and further shrinking buys almost nothing.
constexpr int kMinBlockCells = 512;
/// The smallest block side a store-backed run considers (see plan_ortho_blocks).
constexpr int kMinStoreBlockCells = 256;
/// The label-first path rectifies every camera at 1/4 scale (1/16 of the area)
/// and only the regions a camera wins at full scale. The fine layers resident
/// at once are the labelled cells (one layer) plus the dilation around each
/// region and the blend's per-tile planes; three layers of window cells is a
/// conservative allowance for them.
constexpr double kLabelFirstCoarseAreaFraction = 1.0 / 16.0;
constexpr double kLabelFirstFineLayers = 3.0;

/// The summed tile area charged for a window of `cells` whose cameras' footprints
/// sum to `footprint` cells, under the label-first path.
double label_first_footprint_cells(double footprint, double cells) {
    return std::max(1.0, std::min(footprint, footprint * kLabelFirstCoarseAreaFraction +
                                                 kLabelFirstFineLayers * cells));
}

/// The smallest block side tried when nothing at or above the sides above fits
/// the budget. Only a run that would otherwise coarsen its cell (or be refused)
/// gets here, so every run that fitted keeps its layout. The margin does not
/// shrink with the block, so these sides save only the block's own share of the
/// window, but that is often the difference between the requested resolution and
/// one several times coarser.
constexpr int kMinLastResortBlockCells = 64;

/// The store tile side for a block side: the largest multiple of 16 up to 512
/// that divides it, so each block's origin and extent are tile aligned. A side
/// with no such divisor (an odd forced block_size) keeps the 512-cell tile,
/// which is always a valid store geometry; its writes become read-modify-write.
int store_tile_size_for_block(int block_cells) {
    if (block_cells > 0) {
        for (int candidate = 512; candidate >= 16; candidate -= 16) {
            if (block_cells % candidate == 0) {
                return candidate;
            }
        }
    }
    return 512;
}

/// The checkpoint record of the layout a resumable run builds with: the block
/// side and store tile size, separated by a space.
std::string encode_store_layout(int block_cells, int tile_size) {
    return std::to_string(block_cells) + " " + std::to_string(tile_size);
}

/// Decode encode_store_layout(). False when the text is missing, malformed or
/// outside the ranges the store and the block planner accept.
bool decode_store_layout(const std::string& text, int& block_cells, int& tile_size) {
    std::istringstream in(text);
    int side = 0;
    int tile = 0;
    if (!(in >> side >> tile)) {
        return false;
    }
    std::string extra;
    if (in >> extra) {
        return false;
    }
    if (side <= 0 || tile < 16 || tile > 4096 || tile % 16 != 0) {
        return false;
    }
    block_cells = side;
    tile_size = tile;
    return true;
}
/// Extra margin cells beyond the blend pyramid's support. The pyramid's edge
/// blurs clamp at the window border, so a cell exactly at the support distance
/// still sees a slightly different neighbourhood; a small slack takes the
/// interior out of that region.
constexpr int kBlockMarginSlack = 16;
/// The margin is rounded up to this multiple. The blend's pyramid halves per
/// level, so a window origin that is not a multiple of 2^levels shifts every
/// coarse level by part of a cell against the whole grid's.
constexpr int kBlockMarginAlignment = 64;
/// The fraction of what the block plan leaves over that decoded photographs may
/// use. Applied to the REMAINDER, not to the whole budget: the blocks come first
/// (a smaller cache buys a bigger block, which is the better trade, since a
/// block's margin overhead grows with its perimeter while a cache hit only saves
/// one decode). Half the remainder is the point where the cache stops competing
/// with the block's own peak and still holds a real flight's worth of frames.
constexpr double kPhotoCacheBudgetFraction = 0.5;
/// The photograph cache of a flight too big to keep (the disk-spill regime) only
/// has to hold what a few blocks in a row read: the crops of the cameras one
/// window touches, about 3 bytes per window cell each. A quarter of the busiest
/// window's crops covers the typical block (the busiest one is far above the
/// average) and the tiles the next block shares with this one; the rest of the
/// budget is memory the run would hold without using.
constexpr double kPhotoCacheWorkingSetFraction = 0.25;
/// The absolute ceiling on the decoded-photograph cache, whatever the machine's
/// budget: beyond a couple of gigabytes the reuse stops paying for the bytes.
constexpr std::uint64_t kPhotoCacheMaxBytes = 2048ULL * 1024ULL * 1024ULL;

/// The ground-footprint sampling grid (per axis) the disk spill uses to bound
/// the part of a photograph a block can read. 17 points per axis brackets the
/// footprint's bow under lens distortion and the relief between the DEM's
/// lowest and highest height; the box is padded past the bilinear support, so a
/// pixel the rectifier reads is always inside it.
constexpr int kCropBoxSamples = 17;
/// The decoded-pixel pad added to every side of the crop box: 16 pixels of
/// safety margin for the footprint's own sampling error, plus the bilinear
/// support (one decoded pixel each side, so the 2x2 read block at the box edge
/// stays inside). A correct box makes the rectifier's out-of-crop reads exactly
/// 0.
constexpr int kCropBoxPadPixels = 16 + 1;

/// fill_holes()'s per-cell residency on the ASSEMBLED grid, on top of the
/// assembled labels (4 B) and RGBA (4 B) that are already alive: the same figure
/// kBytesPerCellFinalize's third component already models for the single-piece
/// path, i.e. one channel's float values + validity mask + EDT distance/sites +
/// blocked/fill/is_source flags + result float plane. The Sibson accumulators are
/// banded under kSibsonBandBudgetBytes, so they are a fixed term, not per cell.
constexpr double kBytesPerCellFillHoles = 21.0;
/// The banded Sibson accumulator ceiling (64 MiB of sums + counts in
/// fill_holes) plus room for its band bookkeeping and the EDT's own scratch.
constexpr double kFillHolesFixedBytes = 96.0 * 1024.0 * 1024.0;

/// The lowest and highest valid sample of a surface raster. Scanned once by the
/// caller and passed down: the auto-coarsening search calls the estimator tens
/// of times, and rescanning a 25 M-cell DEM on each one is a pointless cost.
struct HeightRange {
    double lowest = std::numeric_limits<double>::infinity();
    double highest = -std::numeric_limits<double>::infinity();

    bool valid() const { return std::isfinite(lowest) && std::isfinite(highest); }
};

HeightRange surface_height_range(const GeoRaster<float>& surface, float surface_nodata) {
    HeightRange range;
    for (const float h : surface.data) {
        if (h == surface_nodata || std::isnan(h)) {
            continue;
        }
        range.lowest = std::min(range.lowest, static_cast<double>(h));
        range.highest = std::max(range.highest, static_cast<double>(h));
    }
    return range;
}

/// The per-camera tile crop boxes on `grid`, padded the way the rectifier pads
/// them (two cells, and the cell rounding on each edge). This is the same bound
/// orthorectify() allocates against, so the guard's estimate cannot be smaller
/// than the allocation that follows. `predicted_footprint_cells` sums these, so
/// the two can never disagree.
///
/// It must run BEFORE the plane->local node map is allocated (that map is
/// itself `cells * 20 B`, the largest single grid-proportional object here), so
/// it takes no map: it evaluates the exact frame transform at the grid's mid
/// column and the surface's lowest/highest height and uses those two local
/// heights for `camera_footprint_bounds`. The node map it stands in for differs
/// from the exact transform by far less than the footprint's own 1% inflation and
/// three-cell margin.
std::vector<ortho::TileBounds> predicted_footprint_boxes(
    const std::vector<CameraEntry>& cameras, const RasterGrid& grid, const HeightRange& heights,
    const elevation::SurfaceFrame& frame) {
    std::vector<ortho::TileBounds> boxes;
    boxes.reserve(cameras.size());
    if (!heights.valid()) {
        // No surface height range: the whole grid is the only honest bound.
        const ortho::TileBounds whole{0, 0, grid.width, grid.height};
        boxes.assign(cameras.size(), whole);
        return boxes;
    }
    const double lowest = heights.lowest;
    const double highest = heights.highest;

    const Eigen::Vector2d metres_per_unit =
        frame.metres_per_plane_unit(grid.pixel_center(0, grid.height / 2).y());
    const bool mapped = !frame.is_local();
    // `frame` is captured by reference; this lambda allocates nothing.
    const auto to_local = [&frame](const Eigen::Vector3d& p) { return frame.to_local(p); };
    for (const CameraEntry& entry : cameras) {
        ortho::OrthoCamera camera;
        camera.calibration = entry.calibration;
        camera.R = entry.R;
        camera.t = entry.t;
        camera.plane_metres_per_unit = metres_per_unit;
        double local_low = lowest;
        double local_high = highest;
        if (mapped) {
            camera.plane_to_local = to_local;
            camera.local_to_plane = [&frame](const Eigen::Vector3d& p) {
                return frame.to_plane(p);
            };
            const Eigen::Vector2d mid = grid.pixel_center(grid.width / 2, grid.height / 2);
            const Eigen::Vector3d lo =
                to_local(Eigen::Vector3d(mid.x(), mid.y(), lowest));
            const Eigen::Vector3d hi =
                to_local(Eigen::Vector3d(mid.x(), mid.y(), highest));
            local_low = std::min(lo.z(), hi.z());
            local_high = std::max(lo.z(), hi.z());
        }
        boxes.push_back(ortho::camera_footprint_bounds(grid, camera, local_low, local_high, 2));
    }
    return boxes;
}

/// The summed area of every camera's tile crop box over the WHOLE grid. It is
/// the sum of predicted_footprint_boxes(), so the two can never disagree.
double predicted_footprint_cells(const std::vector<CameraEntry>& cameras,
                                 const RasterGrid& grid, const HeightRange& heights,
                                 const elevation::SurfaceFrame& frame) {
    const std::vector<ortho::TileBounds> boxes =
        predicted_footprint_boxes(cameras, grid, heights, frame);
    double total = 0.0;
    for (const ortho::TileBounds& bounds : boxes) {
        total += static_cast<double>(bounds.width) * static_cast<double>(bounds.height);
    }
    return total;
}

/// The source pixel count of the largest photograph, i.e. what ONE decoded
/// frame costs (3 bytes per pixel). Taken from the calibration, which carries
/// the sensor dimensions, so no image has to be decoded to know it; a camera
/// with no recorded sensor size falls back to 1 so the term never vanishes.
double largest_photograph_cells(const std::vector<CameraEntry>& cameras) {
    double largest = 1.0;
    for (const CameraEntry& entry : cameras) {
        const double pixels = static_cast<double>(entry.calibration.width) *
                              static_cast<double>(entry.calibration.height);
        if (std::isfinite(pixels) && pixels > 0.0) {
            largest = std::max(largest, pixels);
        }
    }
    return largest;
}

/// The finest ground pixel any camera resolves, in metres: the smallest
/// (camera height above the surface) / focal length over the flight. The height
/// is measured from a HIGH surface height (the conservative choice: a camera
/// over a hilltop is lower above the ground than over the valley, so its pixel
/// is finer), and the minimum is taken over the cameras so the estimate never
/// overstates the detail the photographs carry. Returns 0 when nothing is
/// finite, which the caller treats as "no scaling".
///
/// `high_surface` is a high PERCENTILE of the valid surface samples (see
/// surface_height_percentile), not the single highest sample. A percentile is
/// conservative like the maximum -- it still measures from near the top of the
/// terrain, so the estimate does not overstate the detail -- but it is not
/// hostage to one outlier: a crane, a mast or a DEM noise spike would otherwise
/// make the "finest ground pixel" tiny and silently disable the scaled decode
/// for the whole run.
double finest_ground_pixel_metres(const std::vector<CameraEntry>& cameras,
                                  const std::vector<Eigen::Vector3d>& plane_centres,
                                  double high_surface) {
    double finest = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < cameras.size(); ++i) {
        const double f = cameras[i].calibration.f;
        const double height = plane_centres[i].z() - high_surface;
        if (!(f > 0.0) || !std::isfinite(f) || !std::isfinite(height) || !(height > 0.0)) {
            continue;
        }
        const double ground_pixel = height / f;
        if (std::isfinite(ground_pixel) && ground_pixel > 0.0) {
            finest = std::min(finest, ground_pixel);
        }
    }
    return std::isfinite(finest) ? finest : 0.0;
}

/// An LRU cache of decoded photographs, bounded by BYTES.
///
/// A block decodes every camera that reaches it; consecutive blocks share most
/// of those cameras, so reusing the decode is the difference between one decode
/// per (block, camera) pair and one per camera. The cache is bounded by the
/// plan's share of the memory budget, so it can never be the reason a run does
/// not fit. Least-recently-used entries are dropped first, and the entry just
/// handed out is always kept (a single photograph larger than the whole cache
/// still works: it stays the only entry).
class PhotoCache {
public:
    /// `decode_denom` is the run's decode scale (1 = full resolution): every
    /// frame is decoded at 1/decode_denom, so a frame costs 1/denom^2 of the
    /// bytes and the cache holds denom^2 times as many. Film cameras are always
    /// decoded at full resolution (their resample needs the scan's own pixels).
    explicit PhotoCache(std::uint64_t budget_bytes, int decode_denom = 1)
        : budget_(budget_bytes), decode_denom_(decode_denom > 0 ? decode_denom : 1) {}

    /// The decoded photograph for `slot`, decoding (and caching) it on a miss.
    /// Returns an empty image when the file cannot be read; the caller turns
    /// that into the same ValueError the uncached path raises. A film camera's
    /// scan is resampled into the film-normalised frame after decoding.
    const Image& get(std::size_t slot, const CameraEntry& entry) {
        const auto found = index_.find(slot);
        if (found != index_.end()) {
            ++hits_;
            entries_[found->second].last = ++clock_;
            return entries_[found->second].image;
        }
        Image image = decode(entry);
        if (image.empty()) {
            static const Image kEmpty;
            return kEmpty;
        }
        const std::uint64_t bytes = static_cast<std::uint64_t>(image.size_bytes());
        evict_for(bytes);
        entries_.push_back(Entry{slot, bytes, ++clock_, std::move(image)});
        index_.emplace(slot, entries_.size() - 1);
        used_ += bytes;
        return entries_.back().image;
    }

    /// Decode `entry` WITHOUT caching it, counting the decode as a miss. This is
    /// the disk-spill path's one decode per camera: the caller writes the frame
    /// to the spill and drops it, so the cache never holds a whole frame.
    Image decode(const CameraEntry& entry) {
        ++misses_;
        // A film camera's scan is resampled into the film-normalised frame, a
        // per-pixel warp that needs the scan's own resolution, so it is never
        // decoded scaled.
        const int denom = entry.film.enabled ? 1 : decode_denom_;
        Image image;
        if (entry.display_channel >= 0) {
            // A multiband TIFF source: the whole-image decode rejects more than
            // four samples, so the display mosaic reads band 0 as grey. The
            // scaled decode does not apply to a TIFF, so this is full
            // resolution.
            image = read_image_channel(entry.image_path, entry.display_channel);
        } else if (denom > 1) {
            image = std::move(read_image_scaled(entry.image_path, denom).image);
        } else {
            image = read_image(entry.image_path);
        }
        if (image.empty()) {
            return image;
        }
        if (entry.film.enabled) {
            if (!entry.film_transform.has_value()) {
                throw Error("BuildOrthomosaic: camera " +
                            std::to_string(entry.camera_id) +
                            " is a film camera without a film transform");
            }
            image = resample_film_image(image, *entry.film_transform, entry.film);
        }
        return image;
    }

    /// The OrthoCamera::image_scale for `entry`: the denominator the frame was
    /// decoded at (1 for a film camera, whose scan is always full resolution).
    double image_scale(const CameraEntry& entry) const {
        // A multiband TIFF is decoded at full resolution (the scaled decode is
        // a JPEG path), so its display image is scale 1.
        if (entry.display_channel >= 0) {
            return 1.0;
        }
        return entry.film.enabled ? 1.0 : static_cast<double>(decode_denom_);
    }

    /// Photographs actually decoded, i.e. the decodes a run paid for.
    std::size_t misses() const { return misses_; }
    /// Cache lookups served without a decode.
    std::size_t hits() const { return hits_; }
    /// The byte capacity this cache was sized to.
    std::uint64_t budget_bytes() const { return budget_; }

    /// True when `slot` is already decoded and resident. Lets a block fetch the
    /// frames it already holds before the ones it must decode, so the decodes
    /// do not evict frames the block is about to read (see the block loop).
    bool contains(std::size_t slot) const { return index_.find(slot) != index_.end(); }

    /// Mark `slot` most-recently-used when it is already cached, so the frames a
    /// following block will need survive the decodes this one does not share.
    /// A miss stays a miss: touching must not decode anything early, or a
    /// prefetch would pay for frames the run may never reach.
    void touch(std::size_t slot) {
        const auto found = index_.find(slot);
        if (found == index_.end()) {
            return;
        }
        entries_[found->second].last = ++clock_;
    }

private:
    struct Entry {
        std::size_t slot = 0;
        std::uint64_t bytes = 0;
        std::uint64_t last = 0;
        Image image;
    };

    /// Drop least-recently-used entries until `incoming` more bytes fit. The
    /// entry being inserted is not in `entries_` yet, so a cache of exactly one
    /// frame's bytes always holds the frame the caller is using.
    void evict_for(std::uint64_t incoming) {
        while (budget_ > 0 && !entries_.empty() && used_ + incoming > budget_) {
            std::size_t victim = 0;
            for (std::size_t i = 1; i < entries_.size(); ++i) {
                if (entries_[i].last < entries_[victim].last) {
                    victim = i;
                }
            }
            used_ -= entries_[victim].bytes;
            index_.erase(entries_[victim].slot);
            entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(victim));
            for (std::size_t i = victim; i < entries_.size(); ++i) {
                index_[entries_[i].slot] = i;
            }
        }
    }

    std::uint64_t budget_ = 0;  ///< 0 = unbounded (the whole-grid path)
    int decode_denom_ = 1;      ///< 1 = full resolution; see the constructor
    std::uint64_t used_ = 0;
    std::uint64_t clock_ = 0;
    std::size_t hits_ = 0;
    std::size_t misses_ = 0;
    std::vector<Entry> entries_;
    std::unordered_map<std::size_t, std::size_t> index_;
};

/// The photographs of one run, served either from the decoded-frame LRU
/// (PhotoCache) or from the disk spill (PhotoTileStore).
///
/// The spill is the large-flight path: each photograph is decoded ONCE, written
/// to a scratch file as tiles, and every block reads back only the crop it
/// needs. When the spill is inactive (no scratch space, or a small run) this is
/// exactly the old PhotoCache behaviour. The two share the same decode
/// accounting, so the summary line means the same thing either way.
class PhotoSource {
public:
    PhotoSource(PhotoCache& cache, ortho::PhotoTileStore* spill)
        : cache_(cache), spill_(spill) {}

    /// True when the disk spill is active.
    bool spilled() const { return spill_ != nullptr; }

    /// The whole decoded frame for `slot`, for a caller that needs full-frame
    /// colour (the gain / affine estimators). With the spill active this reads
    /// the frame back from the scratch file into `scratch` instead of re-decoding
    /// the JPEG, so the run still decodes each photograph once. Without the spill
    /// it is the cached frame itself (no copy). The returned reference is valid
    /// until the next call on this source.
    const Image& full_frame(std::size_t slot, const CameraEntry& entry, Image& scratch) {
        if (spill_ != nullptr) {
            if (!spill_->has(slot)) {
                Image decoded = cache_.decode(entry);
                if (decoded.empty()) {
                    scratch = Image();
                    return scratch;
                }
                spill_->spill(slot, decoded);
            }
            scratch = spill_->read_full(slot);
            return scratch;
        }
        return cache_.get(slot, entry);
    }

    /// Decode and spill `slot` if it is not already on disk. A no-op without the
    /// spill (the LRU decodes on demand). Returns false when the photograph
    /// cannot be read. The block loop calls this before computing a crop box, so
    /// the decoded frame's size is known.
    bool ensure_spilled(std::size_t slot, const CameraEntry& entry) {
        if (spill_ == nullptr || spill_->has(slot)) {
            return true;
        }
        Image decoded = cache_.decode(entry);
        if (decoded.empty()) {
            return false;
        }
        spill_->spill(slot, decoded);
        return true;
    }

    /// Decoded frame size of a spilled slot (0 when absent). Only meaningful
    /// with the spill active and after ensure_spilled().
    int decoded_width(std::size_t slot) const { return spill_ != nullptr ? spill_->width(slot) : 0; }
    int decoded_height(std::size_t slot) const {
        return spill_ != nullptr ? spill_->height(slot) : 0;
    }

    /// A view of the pixels the rectifier should read for `slot`, with the
    /// decoded-pixel origin of that view inside the whole frame. With the spill
    /// active this is the crop box assembled from tiles (or the whole frame when
    /// the box is empty); without it, the cached whole frame (origin 0, no copy).
    /// The view is valid until the next call on this source.
    struct FrameView {
        const Image* image = nullptr;
        int origin_x = 0;
        int origin_y = 0;
        bool is_crop = false;
        int frame_width = 0;   ///< whole decoded frame size, when is_crop
        int frame_height = 0;
    };
    FrameView frame(std::size_t slot, const CameraEntry& entry, const ortho::ImageCropBox& box) {
        if (spill_ != nullptr) {
            if (!ensure_spilled(slot, entry)) {
                return FrameView{};
            }
            const int fw = spill_->width(slot);
            const int fh = spill_->height(slot);
            if (box.empty()) {
                // No usable box: hand back the whole frame, origin 0.
                crop_scratch_ = spill_->read_full(slot);
                return FrameView{&crop_scratch_, 0, 0, false, fw, fh};
            }
            ortho::PhotoTileStore::Crop crop = spill_->crop(slot, box.x0, box.y0, box.x1, box.y1);
            crop_scratch_ = std::move(crop.image);
            return FrameView{&crop_scratch_, crop.origin_x, crop.origin_y, true, fw, fh};
        }
        const Image& image = cache_.get(slot, entry);
        return FrameView{&image, 0, 0, false, 0, 0};
    }

    /// The OrthoCamera::image_scale for `entry` (the decode denominator).
    double image_scale(const CameraEntry& entry) const { return cache_.image_scale(entry); }

    std::size_t misses() const { return cache_.misses(); }
    std::size_t hits() const { return cache_.hits(); }
    std::uint64_t budget_bytes() const { return cache_.budget_bytes(); }
    /// Tiles the spill read from disk (its cache misses); 0 without the spill.
    std::uint64_t tile_reads() const { return spill_ != nullptr ? spill_->tiles_read() : 0; }
    /// Bytes the spill's tile cache holds; 0 without the spill.
    std::uint64_t tile_cache_bytes() const {
        return spill_ != nullptr ? spill_->cached_bytes() : 0;
    }
    bool contains(std::size_t slot) const {
        return spill_ != nullptr ? spill_->has(slot) : cache_.contains(slot);
    }
    void touch(std::size_t slot) {
        if (spill_ == nullptr) {
            cache_.touch(slot);
        }
    }

private:
    PhotoCache& cache_;
    ortho::PhotoTileStore* spill_ = nullptr;
    /// The assembled crop the last frame() returned, kept alive for the caller.
    Image crop_scratch_;
};

/// Wall-clock seconds per phase of a blocked orthomosaic run, accumulated across
/// every block. The block loop is single-threaded (the OpenMP regions inside
/// orthorectify/seamlines/blend are joined before each phase returns), so these
/// are WALL seconds, not summed thread time: a phase's figure is how long the
/// run actually spent in it.
struct OrthoTiming {
    double decode = 0.0;    ///< photo fetch/decode on a cache miss
    double rectify = 0.0;   ///< per-camera rectification (incl. colour apply)
    double seam = 0.0;      ///< seamline/label selection
    double mosaic = 0.0;    ///< mosaic/blending (pyramid)
    double copy = 0.0;      ///< copying the block interior into the output
    double colour = 0.0;    ///< the colour-correction pass before the loop
    double fill = 0.0;      ///< fill_holes after the loop
};

/// Seconds between two steady_clock samples.
double seconds_between(std::chrono::steady_clock::time_point from,
                       std::chrono::steady_clock::time_point to) {
    return std::chrono::duration<double>(to - from).count();
}

/// Estimate one gain per camera per channel over the WHOLE output grid, read on
/// a coarse lattice.
///
/// The coarse grid is the output grid coarsened by `stride`; the photographs are
/// rectified onto it exactly as the block loop rectifies them onto the full grid
/// (same plane frame, same occlusion test), and every coarse cell that two or
/// more cameras cover contributes one sample to each of their overlap pairs. The
/// solve then gives gains that are a property of the FLIGHT, not of a block, so
/// every block applies the same multiplier to the same camera and no block border
/// can disagree with its neighbour.
///
/// MEMORY. The coarse tiles are cropped to their footprints (the same crop the
/// full pass uses) and a coarse tile is 1/stride^2 of the corresponding
/// full-resolution one, so the pass costs a small fraction of a single extra
/// ortho. They are kept only for the duration of this call and released before
/// the block loop allocates anything.
///
/// Returns one {r, g, b} gain per camera, in the entry order of `cameras`.
std::vector<std::array<double, 3>> estimate_camera_gains(
    const std::vector<CameraEntry>& cameras, const elevation::SurfaceFrame& frame,
    const GeoRaster<float>& surface, float surface_nodata,
    const ortho::OrthoSurfaceRange& surface_range, double occlusion_tolerance,
    const RasterGrid& grid, int stride, double fallback_height, PhotoSource& photos,
    const Progress& progress, const std::string& stage,
    const ortho::OcclusionMaxPyramid* occlusion) {
    std::vector<std::array<double, 3>> identity(
        cameras.size(), std::array<double, 3>{1.0, 1.0, 1.0});
    if (cameras.size() < 2 || grid.width <= 0 || grid.height <= 0 || stride <= 0) {
        return identity;
    }

    RasterGrid coarse;
    coarse.pixel_size_x = grid.pixel_size_x * static_cast<double>(stride);
    coarse.pixel_size_y = grid.pixel_size_y * static_cast<double>(stride);
    coarse.origin_x = grid.origin_x;
    coarse.origin_y = grid.origin_y;
    coarse.width = (grid.width + stride - 1) / stride;
    coarse.height = (grid.height + stride - 1) / stride;

    const std::function<Eigen::Vector3d(const Eigen::Vector3d&)> to_local =
        make_plane_to_local(frame, coarse, surface, surface_nodata, fallback_height);
    const Eigen::Vector2d metres_per_unit =
        frame.metres_per_plane_unit(coarse.pixel_center(0, coarse.height / 2).y());

    std::vector<ortho::OrthoTile> tiles;
    tiles.reserve(cameras.size());
    for (std::size_t k = 0; k < cameras.size(); ++k) {
        if (progress.is_cancelled()) {
            throw CancelledError("BuildOrthomosaic cancelled");
        }
        const CameraEntry& entry = cameras[k];
        Image scratch;
        const Image& image = photos.full_frame(k, entry, scratch);
        if (image.empty()) {
            throw ValueError("BuildOrthomosaic: camera " + std::to_string(entry.camera_id) +
                             " has an unreadable image");
        }
        ortho::OrthoCamera camera;
        camera.calibration = entry.calibration;
        camera.R = entry.R;
        camera.t = entry.t;
        camera.image = &image;
        camera.image_scale = photos.image_scale(entry);
        camera.plane_metres_per_unit = metres_per_unit;
        if (to_local) {
            camera.plane_to_local = to_local;
            camera.local_to_plane = [&frame](const Eigen::Vector3d& p) {
                return frame.to_plane(p);
            };
            camera.plane_centre = frame.to_plane(entry.centre_local);
        }
        tiles.push_back(ortho::orthorectify(surface, surface_nodata, coarse, camera,
                                           static_cast<int>(k), occlusion_tolerance, true,
                                           &surface_range, nullptr, nullptr, occlusion));
        progress.update(stage, static_cast<double>(k + 1) / static_cast<double>(cameras.size()));
    }

    // Pair every coarse cell's covering cameras. Iterating the later camera
    // against the earlier ones (j < i) records each pair exactly once; the
    // accumulator itself also normalises the order, so this is only for locality.
    ortho::OverlapAccumulator overlaps;
    for (std::size_t i = 0; i < tiles.size(); ++i) {
        const ortho::OrthoTile& later = tiles[i];
        if (later.empty()) {
            continue;
        }
        for (std::size_t j = 0; j < i; ++j) {
            const ortho::OrthoTile& earlier = tiles[j];
            if (earlier.empty()) {
                continue;
            }
            const int x0 = std::max(earlier.x0, later.x0);
            const int x1 = std::min(earlier.x0 + earlier.width, later.x0 + later.width);
            const int y0 = std::max(earlier.y0, later.y0);
            const int y1 = std::min(earlier.y0 + earlier.height, later.y0 + later.height);
            for (int row = y0; row < y1; ++row) {
                for (int col = x0; col < x1; ++col) {
                    const std::size_t ec = earlier.index(col, row);
                    const std::size_t lc = later.index(col, row);
                    if (earlier.valid[ec] == 0 || later.valid[lc] == 0) {
                        continue;
                    }
                    overlaps.add(static_cast<int>(j), static_cast<int>(i),
                                 &earlier.rgb[ec * 3], &later.rgb[lc * 3]);
                }
            }
        }
    }

    if (overlaps.empty()) {
        if (Log::enabled(LogLevel::Info)) {
            log(LogLevel::Info) << "BuildOrthomosaic: gain compensation found no overlapping "
                                   "camera pairs on the coarse grid; leaving gains at 1";
        }
        return identity;
    }
    const std::vector<ortho::OverlapPair> pairs = overlaps.finish();
    if (Log::enabled(LogLevel::Info)) {
        // The RAW gain range before mean-normalisation is the useful diagnostic:
        // a range hugging 1 means the photographs already agree, while a wide
        // range that normalises flat would mean the solve found no real signal.
        double raw_lo = 1.0;
        double raw_hi = 1.0;
        for (const ortho::OverlapPair& pair : pairs) {
            for (int c = 0; c < 3; ++c) {
                const double a = pair.mean_a[static_cast<std::size_t>(c)];
                const double b = pair.mean_b[static_cast<std::size_t>(c)];
                if (a > 1e-6 && b > 1e-6) {
                    const double ratio = a / b;
                    raw_lo = std::min(raw_lo, ratio);
                    raw_hi = std::max(raw_hi, ratio);
                }
            }
        }
        log(LogLevel::Info) << "BuildOrthomosaic: gain estimate over " << pairs.size()
                            << " overlapping camera pairs, overlap brightness ratio "
                            << raw_lo << " .. " << raw_hi;
    }
    const std::vector<std::array<double, 3>> gains =
        ortho::solve_gains(static_cast<int>(cameras.size()), pairs);

    // The solved gains themselves, per channel, at INFO: the pair/ratio log above
    // says what went IN, this says what came OUT. A range of 1 .. 1 here while the
    // ratios above are wide is the signature of a solve that failed to carry its
    // signal through (the bug this diagnostic was added to catch), so the two
    // lines are meant to be read together.
    if (Log::enabled(LogLevel::Info)) {
        double samples = 0.0;
        for (const ortho::OverlapPair& pair : pairs) {
            samples += pair.count;
        }
        std::ostringstream text;
        text << "BuildOrthomosaic: gain solve used " << pairs.size() << " pairs, "
             << static_cast<std::uint64_t>(samples) << " samples; gains per channel";
        static const char* const kNames[3] = {"r", "g", "b"};
        for (int c = 0; c < 3; ++c) {
            double lo = gains.empty() ? 1.0 : gains.front()[static_cast<std::size_t>(c)];
            double hi = lo;
            double sum = 0.0;
            for (const auto& gain : gains) {
                const double g = gain[static_cast<std::size_t>(c)];
                lo = std::min(lo, g);
                hi = std::max(hi, g);
                sum += g;
            }
            text << ' ' << kNames[c] << "[" << format_number(lo) << " .. "
                 << format_number(hi) << " mean "
                 << format_number(gains.empty() ? 1.0
                                                : sum / static_cast<double>(gains.size()))
                 << ']';
        }
        log(LogLevel::Info) << text.str();
    }
    return gains;
}

constexpr int kGainSampleStride = 8;

// -- the affine colour model's sampling budget -------------------------------
//
// The affine model is fitted on 3-D surface points, not on an output-grid
// raster, so its budget is stated in POINTS rather than in cells. One point
// sampled in C cameras yields up to C(C-1)/2 observations, which for the
// 12-camera aerial fixture is 66 -- and for a 40-camera flight would be 780, so
// the observation list is capped separately rather than letting the point cap
// imply it.
//
// 200 000 points is the brief's figure, and it is also where the returns stop:
// every camera's a and b are already pinned by tens of thousands of
// observations, and a denser lattice changes the fit by far less than the
// 8-bit quantisation the result is applied at. The solve's own memory is 2
// unknowns per camera per channel and nothing per observation (the pair
// statistics are accumulated as they are met).
constexpr std::uint64_t kAffineMaxPoints = 200000;
/// The observation cap: 32 B each, so 256 MB at the very worst, and only
/// reachable by a very large flight seen by very many cameras at once. Reaching
/// it truncates the sample rather than failing -- 8 M disagreement measurements
/// still pin a two-parameter model.
constexpr std::size_t kAffineMaxObservations = 8000000;
/// The smallest rectifier score a sample may carry. The rectifier's score is
/// cos(view) * border taper, in (0, 1]; 0.15 rejects the taper's outer 15% of
/// the image border and views more oblique than about 81 degrees. A border pixel
/// is a bilinear read across a compressed gradient, so its stored value is a
/// poor measurement of the surface's colour -- exactly what the model must not
/// be fitted to.
constexpr double kAffineMinSampleScore = 0.15;

/// Sample the paired observations the AFFINE colour model is fitted to, and
/// solve it.
///
/// Sampling is on 3-D SURFACE points, not on output-grid overlap means. The two
/// are not equivalent: a mean over an overlap region throws away the spread
/// (dark vs bright parts of the shared area), and that spread is the only thing
/// that separates the gain from the offset. One surface point sampled in several
/// cameras gives the pair (I_i, I_j) the affine model needs.
///
/// The lattice is the DEM's own cell grid thinned by `stride`, capped at
/// `kAffineMaxPoints` points overall. Each point is projected into every camera
/// with orthorectify()'s visibility test (project_surface_point), and its colour
/// is read bilinearly from the photograph at its working resolution. Points seen
/// by three or more cameras contribute one observation per camera PAIR; points
/// seen by fewer than two contribute nothing.
///
/// MEMORY. Nothing here is grid-sized. Each camera holds one `SurfaceSample`
/// (24 B: two doubles and a score) per lattice point it actually sees, plus one
/// three-float colour per such point, and both are released as soon as the
/// observations are formed; the observations themselves are 32 B each and capped
/// at kAffineMaxObservations. Photographs go through the caller's LRU cache,
/// exactly like the rectify loop, so the sampler is not a second full decode of
/// the flight.
std::vector<ortho::CameraColour> estimate_camera_colours(
    const std::vector<CameraEntry>& cameras, const elevation::SurfaceFrame& frame,
    const GeoRaster<float>& surface, float surface_nodata,
    const ortho::OrthoSurfaceRange& surface_range, double occlusion_tolerance,
    const RasterGrid& grid, int stride, PhotoSource& photos, const Progress& progress,
    const std::string& stage, const ortho::OcclusionMaxPyramid* occlusion) {
    std::vector<ortho::CameraColour> identity(cameras.size());
    if (cameras.size() < 2 || grid.width <= 0 || grid.height <= 0 || stride <= 0 ||
        surface.empty()) {
        // The affine model needs at least two cameras that see the same surface
        // point. A single-camera ortho (or an empty surface) has nothing to
        // solve, so it keeps the identity: the mosaicked colours are exactly the
        // uncorrected product, never an error.
        log(LogLevel::Info)
            << "BuildOrthomosaic: affine colour correction skipped ("
            << cameras.size() << " camera(s)); using the identity model";
        return identity;
    }

    // The lattice lives on the DEM, and only its VALID samples are used: a
    // nodata cell has no surface point to sample the photographs at.
    const RasterGrid& dem_grid = surface.grid;
    int dem_stride =
        std::max(stride, 1) * std::max(1, static_cast<int>(std::lround(
                                              grid.pixel_size_x / dem_grid.pixel_size_x)));

    // Size the sampling stride from the DEM: the requested stride scaled by the
    // output-cell / DEM-cell ratio (so a coarser ortho samples a proportionally
    // coarser lattice), then doubled until the total stays under the cap.
    // Doubling keeps the lattice aligned to the DEM's own cells and converges in
    // a handful of steps; the sample set therefore does follow the output
    // resolution -- `dem_stride` above already changed with grid.pixel_size.
    std::uint64_t columns = static_cast<std::uint64_t>((dem_grid.width + dem_stride - 1) / dem_stride);
    std::uint64_t rows = static_cast<std::uint64_t>((dem_grid.height + dem_stride - 1) / dem_stride);
    while (columns * rows > static_cast<std::uint64_t>(kAffineMaxPoints) && dem_stride < 4096) {
        dem_stride *= 2;
        columns = static_cast<std::uint64_t>((dem_grid.width + dem_stride - 1) / dem_stride);
        rows = static_cast<std::uint64_t>((dem_grid.height + dem_stride - 1) / dem_stride);
    }

    const std::size_t camera_count = cameras.size();
    std::vector<ortho::OrthoCamera> ortho_cameras(camera_count);
    const auto to_local = [&frame](const Eigen::Vector3d& p) { return frame.to_local(p); };
    const Eigen::Vector2d metres_per_unit =
        frame.metres_per_plane_unit(grid.pixel_center(0, grid.height / 2).y());
    for (std::size_t k = 0; k < camera_count; ++k) {
        const CameraEntry& entry = cameras[k];
        ortho::OrthoCamera& camera = ortho_cameras[k];
        camera.calibration = entry.calibration;
        camera.R = entry.R;
        camera.t = entry.t;
        camera.plane_metres_per_unit = metres_per_unit;
        if (!frame.is_local()) {
            camera.plane_to_local = to_local;
            camera.local_to_plane = [&frame](const Eigen::Vector3d& p) { return frame.to_plane(p); };
            camera.plane_centre = frame.to_plane(entry.centre_local);
        }
    }

    // -- pass 1: where does each lattice point land in each camera? -----------
    // The photographs are not needed yet, so this pass costs a projection and an
    // occlusion march per (point, camera) and nothing else. A point no camera
    // sees is dropped before any image is decoded.
    //
    // Storage is per camera and COMPACT: each camera's `pixels[k]` grows in
    // lockstep with its `points_by_camera[k]` entry, so camera k's n-th colour
    // vector belongs to the n-th point in its list. A dense C x points lattice
    // would be mostly empty -- most cameras see only part of the site -- and
    // would make the sampler's memory follow the camera count rather than the
    // number of actual observations.
    std::vector<std::vector<ortho::SurfaceSample>> pixels(camera_count);
    std::vector<std::pair<int, ortho::SurfaceSample>> at_point;
    std::vector<std::vector<int>> points_by_camera(camera_count);
    std::size_t point_count = 0;
    for (std::uint64_t y = 0; y < rows; ++y) {
        if (progress.is_cancelled()) {
            throw CancelledError("BuildOrthomosaic cancelled");
        }
        for (std::uint64_t x = 0; x < columns; ++x) {
            const int col = static_cast<int>(x) * dem_stride;
            const int row = static_cast<int>(y) * dem_stride;
            if (!dem_grid.contains_pixel(col, row)) {
                continue;
            }
            const float h = surface.at(col, row);
            if (h == surface_nodata || std::isnan(h)) {
                continue;
            }
            const Eigen::Vector2d xy = dem_grid.pixel_center(col, row);
            const Eigen::Vector3d p(xy.x(), xy.y(), static_cast<double>(h));
            at_point.clear();
            for (std::size_t k = 0; k < camera_count; ++k) {
                ortho::SurfaceSample sample;
                if (!ortho::project_surface_point(surface, surface_nodata, ortho_cameras[k],
                                                  occlusion_tolerance, p, surface_range,
                                                  sample, occlusion)) {
                    continue;
                }
                // A pixel the rectifier would score near zero is at the image
                // border (stretched) or seen at a grazing angle: poor evidence
                // for a colour model, so it is not offered as one.
                if (sample.score < kAffineMinSampleScore) {
                    continue;
                }
                at_point.emplace_back(static_cast<int>(k), sample);
            }
            if (at_point.size() < 2) {
                continue;  // seen by one camera: no pair, no observation
            }
            // Commit the point. Ordering inside `at_point` is by camera index,
            // so every camera's list stays ascending in point id and the pair
            // merge below is a straight walk.
            const int local = static_cast<int>(point_count);
            for (const auto& [k, sample] : at_point) {
                points_by_camera[static_cast<std::size_t>(k)].push_back(local);
                pixels[static_cast<std::size_t>(k)].push_back(sample);
            }
            ++point_count;
        }
        progress.update(stage, 0.5 * (static_cast<double>(y + 1) / static_cast<double>(rows)));
    }
    ortho_cameras.clear();
    ortho_cameras.shrink_to_fit();

    if (point_count == 0) {
        if (Log::enabled(LogLevel::Info)) {
            log(LogLevel::Info) << "BuildOrthomosaic: affine colour model found no surface point "
                                   "seen by two or more cameras; leaving every camera at the "
                                   "identity";
        }
        return identity;
    }

    // -- pass 2: read each camera's colour at its own lattice points ----------
    // One decode per camera (through the LRU cache), then every point that
    // camera saw. `pixels[k][i]` and `colour[k][i]` both belong to
    // `points_by_camera[k][i]`, so every vector shares one index.
    std::vector<std::vector<std::array<float, 3>>> colour(camera_count);
    for (std::size_t k = 0; k < camera_count; ++k) {
        if (progress.is_cancelled()) {
            throw CancelledError("BuildOrthomosaic cancelled");
        }
        if (points_by_camera[k].empty()) {
            continue;
        }
        const CameraEntry& entry = cameras[k];
        Image scratch;
        const Image& image = photos.full_frame(k, entry, scratch);
        if (image.empty()) {
            throw ValueError("BuildOrthomosaic: camera " + std::to_string(entry.camera_id) +
                             " has an unreadable image");
        }
        colour[k].resize(pixels[k].size());
        const double image_scale = photos.image_scale(entry);
        for (std::size_t i = 0; i < pixels[k].size(); ++i) {
            std::uint8_t rgb[3] = {0, 0, 0};
            pixels[k][i].sample_colour(image, image_scale, rgb);
            colour[k][i] = {static_cast<float>(rgb[0]) * (1.0F / 255.0F),
                            static_cast<float>(rgb[1]) * (1.0F / 255.0F),
                            static_cast<float>(rgb[2]) * (1.0F / 255.0F)};
        }
        // The samples are spent once the colour is read, and the photograph is
        // about to be handed back to the cache: release both now, so the peak
        // while the observations are being formed is the observations alone.
        pixels[k].clear();
        pixels[k].shrink_to_fit();
        progress.update(stage, 0.5 + 0.4 * (static_cast<double>(k + 1) /
                                           static_cast<double>(colour.size())));
    }
    pixels.clear();
    pixels.shrink_to_fit();

    // -- pair extraction and solve --------------------------------------------
    // The pairing (with its fair per-camera share of the observation cap) lives
    // in colour_model.cpp so it can be unit-tested without a flight.
    std::vector<ortho::ColourObservation> observations =
        ortho::pair_observations(points_by_camera, colour, kAffineMaxObservations);
    colour.clear();
    colour.shrink_to_fit();
    points_by_camera.clear();
    points_by_camera.shrink_to_fit();

    if (observations.empty()) {
        // No surface point was seen by two cameras: there is no disagreement to
        // minimise, so the identity model is the correct answer. This covers a
        // single camera, a flight with no overlap, and a DEM whose valid samples
        // fall outside every camera.
        log(LogLevel::Info)
            << "BuildOrthomosaic: affine colour correction found no overlapping "
               "camera observations; using the identity model";
        return identity;
    }

    const std::vector<ortho::CameraColour> solved =
        ortho::solve_affine_colours(static_cast<int>(cameras.size()), observations);

    if (Log::enabled(LogLevel::Info)) {
        std::ostringstream text;
        text << "BuildOrthomosaic: affine colour model over " << point_count
             << " surface points, " << observations.size() << " camera-pair observations;";
        static const char* const kNames[3] = {"r", "g", "b"};
        for (std::size_t c = 0; c < 3; ++c) {
            double g_lo = 1.0;
            double g_hi = 1.0;
            double o_lo = 0.0;
            double o_hi = 0.0;
            for (const ortho::CameraColour& colour_of : solved) {
                const double a = colour_of.gain[c];
                const double b = colour_of.offset[c];
                g_lo = std::min(g_lo, a);
                g_hi = std::max(g_hi, a);
                o_lo = std::min(o_lo, b);
                o_hi = std::max(o_hi, b);
            }
            text << ' ' << kNames[c] << "[gain " << format_number(g_lo) << " .. "
                 << format_number(g_hi) << ", offset " << format_number(o_lo) << " .. "
                 << format_number(o_hi) << " grey]";
        }
        log(LogLevel::Info) << text.str();
    }
    return solved;
}

}  // namespace

// -- per-camera colour correction -------------------------------------------
//
// The model must be the SAME for every block (a block that solved its own would
// disagree with its neighbour at the border), so it is estimated ONCE over the
// whole flight before the block loop runs, and applied per camera inside each
// block. The gain estimate never needs every cell: a coarse lattice of sample
// cells gives each overlapping pair hundreds of colour samples, which pins a
// per-channel mean far more precisely than a gain needs, at a memory cost of a
// few megabytes rather than a whole extra ortho. The affine estimate samples
// surface points instead (see estimate_camera_colours), because a gain and an
// offset need the SPREAD across a shared area, not just its mean.

int block_margin_cells(int block_cells, int pyramid_levels) {
    // The margin exists to make a block's interior identical to the whole grid's
    // there, so its size is set by the operators that read across cells, not by
    // the block size:
    //   * the mosaic blend at `pyramid_levels` reads pyramid_support_cells()
    //     cells (126 at the 6-level cap), plus kBlockMarginSlack for the
    //     edge-clamped blurs;
    //   * the seam labeller's own multi-scale pass bottoms out at its 4x level,
    //     whose 5-tap blurs and alpha-expansion stay well inside that.
    // A block must be at least twice the margin for the interior to be the
    // majority of the window; below that the caller should use a bigger block.
    if (block_cells <= 0) {
        return 0;
    }
    const int levels = std::max(0, pyramid_levels);
    // TWO supports, not one. The margin must cover (a) the pyramid READ: a level-0
    // cell the pyramid touches reads up to `support` cells away, and (b) the
    // FILL growth: those cells may themselves be invalid in this tile and take
    // their colour from a chain of filled neighbours reaching `support` cells
    // further out again. One support would leave the second hop clipped at the
    // window border, which is exactly the difference the blocked-vs-whole-grid
    // blend showed.
    const int needed = 2 * ortho::pyramid_support_cells(levels) + kBlockMarginSlack;
    // Round UP to a multiple of kBlockMarginAlignment. That is not cosmetic: the
    // blend's pyramid decimates by two per level, so a window whose origin is not
    // a multiple of 2^levels has its coarse levels offset by a fraction of a
    // cell relative to the whole grid's, and a block's coarse-level samples would
    // then be interpolations BETWEEN global ones rather than equal to them.
    // Block origins are multiples of the block side (a power of two >= 512), so
    // an aligned margin makes every window origin a multiple of 64 as well.
    const int aligned = ((needed + kBlockMarginAlignment - 1) / kBlockMarginAlignment) *
                        kBlockMarginAlignment;
    return std::max(kBlockMarginAlignment, aligned);
}

/// The peak of the fill_holes stage that runs ONCE on the assembled raster after
/// the last block (fill_holes=true). It is a first-class part of a blocked run's
/// peak, not an afterthought: the assembled labels and RGBA stay alive while one
/// channel's float plane, validity mask, EDT and Sibson accumulators are built,
/// and on a big grid that is several hundred megabytes.
///
/// The fill is TILED (fill_smooth_rgba_holes_tiled): a grid that fits one window
/// still pays the old whole-grid figure, but a larger one pays only the assembled
/// labels + RGBA, the bit-packed exterior mask, ONE window's fill peak, and the
/// coarse fallback's fixed peak -- not 21 B on every cell.
double estimate_fill_holes_peak_bytes(std::uint64_t output_cells, bool texture_fill,
                                      bool store_backed) {
    const double cells = static_cast<double>(output_cells);
    double texture_window_bytes = 0.0;
    if (texture_fill) {
        // Texture completion is per component and only one component window is
        // resident at a time. The window is capped directly by max_window_cells
        // -- a sqrt(N) bounding box is NOT a bound, because a thin diagonal
        // component of few cells can span the whole raster. Per window cell,
        // straight from the implementation:
        //   Level rgb + hole + valid                3 + 1 + 1 = 5 B
        //   source_mask                                        1 B
        //   int32 nearest-neighbour field                      4 B
        //   sources + targets (std::size_t each)         8 + 8 = 16 B
        //   vote sums (3 double) + counts (uint32)      24 + 4 = 28 B
        //                                                    = 54 B
        // The coarser pyramid levels add at most a third of the finest again, so
        // the peak is 54 * 4/3 = 72 B per window cell. No run can use more
        // windows than the output has cells, hence min(cap, output_cells).
        const ortho::TextureFillOptions texture_defaults;
        const double window_cells =
            std::min(static_cast<double>(texture_defaults.max_window_cells), cells);
        texture_window_bytes = window_cells * 72.0 /* bytes per window cell, see above */;
        // The texture path also holds two whole-grid u8 masks beside the RGBA:
        // `was_hole` (the pre-fill alpha snapshot) and `mask` (the cells the
        // smooth pass filled, which the texture pass may touch). 2 B per cell.
        texture_window_bytes += cells * 2.0;
    }
    // The assembled labels (run-length, kBytesPerCellAssembledLabels) and RGBA
    // (4 B) are alive through the fill.
    // A store-backed run keeps only the labels resident for the assembled grid;
    // its RGBA is on disk.
    const double assembled =
        cells * (kBytesPerCellAssembledLabels + (store_backed ? 0.0 : 4.0 /* result RGBA */));
    // One window covers the whole grid: the global fill runs, exactly as before
    // (a store-backed run reads the grid into memory for it, so the RGBA is
    // resident for that stage).
    const double window_side =
        static_cast<double>(ortho::detail::kFillTileCells + 2 * ortho::detail::kFillTileMargin);
    const double window_cells = window_side * window_side;
    if (cells <= window_cells) {
        return assembled + (store_backed ? cells * 4.0 : 0.0) + cells * kBytesPerCellFillHoles +
               kFillHolesFixedBytes + texture_window_bytes;
    }
    // Tiled: two bit-packed masks (1 bit per cell each, 1/4 B per cell total):
    // the original-hole mask (so a window restores holes an earlier tile filled)
    // and the exterior mask (interior_only). One window's fill peak is
    // (tile + 2*margin)^2 * (4 RGBA + 1 region mask + 21 fill).
    const double masks = cells / 4.0;
    const double one_window = window_cells * (4.0 + 1.0 + kBytesPerCellFillHoles);
    // The coarse fallback runs on at most kFillCoarseMaxCells cells. Its two
    // stages do not overlap: the downsample holds the coarse RGBA (4 B) plus the
    // three double sums and the uint32 count (28 B) while it builds, then frees
    // the accumulators and runs the fill (4 RGBA + 21). Charge the larger. The
    // coarse region mask (1 B per coarse cell) is alive through BOTH stages.
    // The store-backed fill caps its coarse grid far lower, so the fallback is a
    // small fixed term there instead of the ~0.6 GB the in-memory fill reserves.
    const double coarse_cells = static_cast<double>(
        store_backed ? ortho::detail::kFillStoreCoarseMaxCells
                     : ortho::detail::kFillCoarseMaxCells);
    const double coarse =
        coarse_cells * (std::max(4.0 + 28.0, 4.0 + kBytesPerCellFillHoles) + 1.0);
    // The store path also holds one interior tile copy while it patches back,
    // and a band of rows; both are far below one window.
    return assembled + masks + one_window + coarse + kFillHolesFixedBytes +
           texture_window_bytes;
}

double estimate_colour_pass_peak_bytes(int camera_count) {
    // No footprint information: assume every sampled point is seen by every
    // camera (the loosest bound the pass can reach).
    return estimate_colour_pass_peak_bytes(camera_count, static_cast<double>(camera_count));
}

double estimate_colour_pass_peak_bytes(int camera_count, double overlap_depth) {
    const double cameras = static_cast<double>(std::max(camera_count, 1));
    // The sampler holds, per (point, camera) sighting, the sample (position +
    // score), the point id and the colour (three floats); the observation list
    // is then built from them. A sighting exists only where the camera's
    // footprint covers the point, so the number of sightings is the point count
    // times how many cameras can cover one point (`overlap_depth`), not times
    // the whole flight: a 214-photograph survey overlaps each point in a few
    // tens of photographs, not 214. The sampler releases a camera's sample
    // array as its colours are read, so summing all three per sighting is an
    // upper bound rather than a tight one.
    const double depth = std::min(cameras, std::max(1.0, overlap_depth));
    const double per_sample = static_cast<double>(sizeof(ortho::SurfaceSample)) + 4.0 +
                              static_cast<double>(3U * sizeof(float));
    const double points = static_cast<double>(kAffineMaxPoints);
    const double samples = points * depth;
    // A point seen by `depth` cameras yields up to depth * (depth - 1) / 2
    // observations (one per camera pair); the list is capped separately.
    const double observations =
        std::min(static_cast<double>(kAffineMaxObservations), points * depth * (depth - 1.0) / 2.0);
    return samples * per_sample +
           observations * static_cast<double>(sizeof(ortho::ColourObservation));
}

int colour_pass_overlap_depth(int grid_width, int grid_height,
                              const std::vector<ortho::TileBounds>& camera_boxes,
                              int camera_count) {
    const int cameras = std::max(camera_count, 1);
    if (camera_boxes.empty() || grid_width <= 0 || grid_height <= 0) {
        return cameras;
    }
    // The deepest overlap of the camera boxes, measured on a coarse lattice of at
    // most 256 x 256 cells with a 2-D difference array (O(boxes + cells)). A box
    // marks every lattice cell it touches, so the figure is never below the true
    // depth at any grid cell.
    const int side = std::max(1, (std::max(grid_width, grid_height) + 255) / 256);
    const int columns = (grid_width + side - 1) / side;
    const int rows = (grid_height + side - 1) / side;
    std::vector<int> diff(static_cast<std::size_t>(columns + 1) *
                              static_cast<std::size_t>(rows + 1),
                          0);
    const auto at = [&](int c, int r) -> int& {
        return diff[static_cast<std::size_t>(r) * static_cast<std::size_t>(columns + 1) +
                    static_cast<std::size_t>(c)];
    };
    bool any = false;
    for (const ortho::TileBounds& box : camera_boxes) {
        if (box.width <= 0 || box.height <= 0) {
            continue;
        }
        const int x0 = std::max(0, box.x0);
        const int y0 = std::max(0, box.y0);
        const int x1 = std::min(grid_width, box.x0 + box.width);
        const int y1 = std::min(grid_height, box.y0 + box.height);
        if (x0 >= x1 || y0 >= y1) {
            continue;
        }
        const int c0 = x0 / side;
        const int c1 = (x1 - 1) / side + 1;
        const int r0 = y0 / side;
        const int r1 = (y1 - 1) / side + 1;
        at(c0, r0) += 1;
        at(c1, r0) -= 1;
        at(c0, r1) -= 1;
        at(c1, r1) += 1;
        any = true;
    }
    if (!any) {
        return 1;
    }
    int deepest = 1;
    std::vector<int> row_sum(static_cast<std::size_t>(columns + 1), 0);
    for (int r = 0; r < rows; ++r) {
        int running = 0;
        for (int c = 0; c < columns; ++c) {
            row_sum[static_cast<std::size_t>(c)] += at(c, r);
            running += row_sum[static_cast<std::size_t>(c)];
            deepest = std::max(deepest, running);
        }
        row_sum[static_cast<std::size_t>(columns)] += at(columns, r);
    }
    return std::min(cameras, deepest);
}

double estimate_block_peak_bytes(std::uint64_t window_cells, double window_footprint_cells,
                                 bool has_node_map, double photo_cells,
                                 std::uint64_t output_cells,
                                 std::uint64_t photo_cache_bytes, bool fill_holes,
                                 bool ghosting, bool seam_merge, bool texture_fill) {
    // The window's stages are the estimator the whole-grid path already uses,
    // with the window's (block + margin) cell count and its own footprint. The
    // assembled output raster (RGBA, 4 B) plus its seam labels (run-length,
    // kBytesPerCellAssembledLabels) is resident from the first block on and
    // grows to the full output grid.
    const double window = estimate_peak_bytes(window_cells, window_footprint_cells, has_node_map,
                                              photo_cells, ghosting, seam_merge);
    const double assembled = static_cast<double>(output_cells) *
                             (kBytesPerCellAssembledLabels + 4.0 /* result RGBA */);
    const double staged = window + assembled;
    // fill_holes runs after the last block on the assembled grid, so its own
    // peak is a separate candidate for the run's maximum, not a summand.
    const double filled =
        fill_holes ? estimate_fill_holes_peak_bytes(output_cells, texture_fill) : 0.0;
    // The photo cache is alive through all of it.
    return std::max(staged, filled) + static_cast<double>(photo_cache_bytes);
}

double ortho_whole_grid_peak_bytes(std::uint64_t cells, double footprint_cells,
                                   bool has_node_map, double photo_cells, bool ghosting,
                                   bool seam_merge) {
    return estimate_peak_bytes(cells, footprint_cells, has_node_map, photo_cells, ghosting,
                               seam_merge);
}

double max_window_footprint_cells(int grid_width, int grid_height, int block_cells,
                                  int margin_cells, int columns, int rows,
                                  const std::vector<ortho::TileBounds>& camera_boxes) {
    if (camera_boxes.empty() || grid_width <= 0 || grid_height <= 0 || columns <= 0 || rows <= 0) {
        return 0.0;
    }
    const int side = std::max(1, block_cells);
    const int margin = std::max(0, margin_cells);
    double worst = 0.0;
    // Every block's window is the block grown by `margin` on each side and
    // clipped to the grid -- exactly what window_grid_for() forms in the block
    // loop. The window's footprint is the sum over the cameras of the area of
    // (box ∩ window): a camera whose box misses the window contributes nothing,
    // which is what makes a sparse flight cheap.
    for (int br = 0; br < rows; ++br) {
        const int by0 = br * side;
        const int by1 = std::min(grid_height, by0 + side);
        if (by0 >= by1) {
            continue;
        }
        const int wy0 = std::max(0, by0 - margin);
        const int wy1 = std::min(grid_height, by1 + margin);
        for (int bc = 0; bc < columns; ++bc) {
            const int bx0 = bc * side;
            const int bx1 = std::min(grid_width, bx0 + side);
            if (bx0 >= bx1) {
                continue;
            }
            const int wx0 = std::max(0, bx0 - margin);
            const int wx1 = std::min(grid_width, bx1 + margin);
            double sum = 0.0;
            for (const ortho::TileBounds& box : camera_boxes) {
                if (box.width <= 0 || box.height <= 0) {
                    continue;
                }
                const int ix0 = std::max(box.x0, wx0);
                const int iy0 = std::max(box.y0, wy0);
                const int ix1 = std::min(box.x0 + box.width, wx1);
                const int iy1 = std::min(box.y0 + box.height, wy1);
                if (ix0 < ix1 && iy0 < iy1) {
                    sum += static_cast<double>(ix1 - ix0) * static_cast<double>(iy1 - iy0);
                }
            }
            worst = std::max(worst, sum);
        }
    }
    return worst;
}

int max_window_cameras(int grid_width, int grid_height, int block_cells, int margin_cells,
                       int columns, int rows,
                       const std::vector<ortho::TileBounds>& camera_boxes) {
    if (camera_boxes.empty() || grid_width <= 0 || grid_height <= 0 || columns <= 0 || rows <= 0) {
        return 0;
    }
    const int side = std::max(1, block_cells);
    const int margin = std::max(0, margin_cells);
    int worst = 0;
    for (int br = 0; br < rows; ++br) {
        const int by0 = br * side;
        const int by1 = std::min(grid_height, by0 + side);
        if (by0 >= by1) {
            continue;
        }
        const int wy0 = std::max(0, by0 - margin);
        const int wy1 = std::min(grid_height, by1 + margin);
        for (int bc = 0; bc < columns; ++bc) {
            const int bx0 = bc * side;
            const int bx1 = std::min(grid_width, bx0 + side);
            if (bx0 >= bx1) {
                continue;
            }
            const int wx0 = std::max(0, bx0 - margin);
            const int wx1 = std::min(grid_width, bx1 + margin);
            int count = 0;
            for (const ortho::TileBounds& box : camera_boxes) {
                if (box.width <= 0 || box.height <= 0) {
                    continue;
                }
                if (std::max(box.x0, wx0) < std::min(box.x0 + box.width, wx1) &&
                    std::max(box.y0, wy0) < std::min(box.y0 + box.height, wy1)) {
                    ++count;
                }
            }
            worst = std::max(worst, count);
        }
    }
    return worst;
}

namespace {

OrthoBlockPlan plan_ortho_blocks_impl(const OrthoBlockPlanInput& input,
                                      bool bounded_colour_depth) {
    const std::uint64_t width = static_cast<std::uint64_t>(std::max(0, input.grid_width));
    const std::uint64_t height = static_cast<std::uint64_t>(std::max(0, input.grid_height));
    const std::uint64_t output_cells = width * height;

    // The colour pass runs before the block loop and frees almost everything it
    // allocates, so its peak is a separate candidate for the run's maximum.
    const double surface_resident = std::max(0.0, input.surface_resident_bytes);
    const double colour_peak =
        input.colour_correction
            ? estimate_colour_pass_peak_bytes(
                  input.camera_count,
                  bounded_colour_depth
                      ? static_cast<double>(colour_pass_overlap_depth(
                            input.grid_width, input.grid_height, input.camera_boxes,
                            input.camera_count))
                      : static_cast<double>(input.camera_count)) +
                  std::max(0.0, input.colour_surface_bytes)
            : 0.0;

    OrthoBlockPlan plan;
    const double whole_footprint =
        input.label_first_tiles
            ? label_first_footprint_cells(input.footprint_cells,
                                          static_cast<double>(output_cells))
            : input.footprint_cells;

    /// Everything about one candidate block side, so the override, the search
    /// and the "even the minimum does not fit" fallback all agree.
    const auto plan_for_side = [&](int side) {
        OrthoBlockPlan out;
        out.block_cells = side;
        // The margin must cover the mosaic pyramid's support at the depth every
        // block applies: that depth is the WHOLE grid's, so all blocks use the
        // same operator (a shallower pyramid leaves a visible step at its next
        // scale). The margin is therefore raised to the support plus a slack for
        // the edge-clamped blurs, never the depth lowered to a smaller margin.
        int depth = 0;
        if (width > 0 && height > 0) {
            depth = ortho::pyramid_level_count(static_cast<int>(width),
                                              static_cast<int>(height));
        }
        out.levels = depth;
        out.margin_cells = block_margin_cells(side, depth);
        const std::uint64_t step = static_cast<std::uint64_t>(std::max(1, side));
        out.columns = std::max(1, static_cast<int>((width + step - 1) / step));
        out.rows = std::max(1, static_cast<int>((height + step - 1) / step));
        const std::uint64_t window_w =
            std::min<std::uint64_t>(width, static_cast<std::uint64_t>(side + 2 * out.margin_cells));
        const std::uint64_t window_h =
            std::min<std::uint64_t>(height, static_cast<std::uint64_t>(side + 2 * out.margin_cells));
        const std::uint64_t window_cells = std::max<std::uint64_t>(1, window_w * window_h);
        // A window sees every camera whose crop box touches it. Clipping never
        // grows a box, so the window's footprint is at most the whole grid's AND
        // at most one window per camera; the smaller bound keeps a fully
        // overlapping oblique flight (every camera sees the whole site) honest
        // without overstating a sparse one.
        const double by_cameras =
            static_cast<double>(std::max(1, input.camera_count)) *
            static_cast<double>(window_cells);
        double window_footprint =
            std::max(1.0, std::min(input.footprint_cells, by_cameras));
        // When the per-camera boxes are known, charge the window what the block
        // loop actually rectifies: the sum over the cameras of (box ∩ window),
        // maximised over every block. It is still capped by the old bound so a
        // fully overlapping flight is never overstated.
        if (!input.camera_boxes.empty()) {
            const double real = max_window_footprint_cells(
                static_cast<int>(width), static_cast<int>(height), side, out.margin_cells,
                out.columns, out.rows, input.camera_boxes);
            if (real > 0.0) {
                window_footprint = std::max(1.0, std::min(window_footprint, real));
            }
        }

        // The fixed part: one window's stages plus the assembled raster, and the
        // assembled-grid fill_holes that runs after the last block. Whichever is
        // larger is the block's own peak; the cache comes on top of the larger.
        // A store-backed run charges the cameras' working planes beyond the
        // window model by the area they actually rectify in the busiest window
        // (the summed camera footprints clipped to the window, already computed
        // above as `window_footprint`), not by camera_count * full window cells:
        // a sparse or high-overlap flight has many small footprints reaching one
        // window, and charging each the whole window made the plan pick a needlessly
        // tiny block (4x more blocks and decodes) while peak memory stayed flat.
        // When footprints cover the window this equals the calibrated
        // cameras * window_cells charge exactly.
        if (input.label_first_tiles) {
            window_footprint = label_first_footprint_cells(
                window_footprint, static_cast<double>(window_cells));
        }
        double per_camera_window_bytes = 0.0;
        if (input.store_backed_output) {
            per_camera_window_bytes = window_footprint * kStoreBytesPerCameraWindowCell;
        }
        const double staged =
            estimate_peak_bytes(window_cells, window_footprint, input.has_node_map,
                                input.photo_cells, input.ghosting_filter, input.seam_merge) +
            static_cast<double>(output_cells) *
                (kBytesPerCellAssembledLabels + (input.store_backed_output ? 0.0 : 4.0)) +
            (input.store_backed_output ? kStoreOutputReserveBytes : 0.0) +
            per_camera_window_bytes;
        const double filled =
            input.fill_holes
                ? estimate_fill_holes_peak_bytes(output_cells, input.texture_fill,
                                                 input.store_backed_output)
                : 0.0;
        const double fixed = std::max(std::max(staged, filled), colour_peak) + surface_resident;
        out.estimated_window_bytes = staged + surface_resident;
        out.estimated_fill_bytes = filled;

        // What is left of the budget may go to decoded photographs, up to half of
        // it (the rest is headroom for the process and the document), never more
        // than the whole flight, and never above the absolute cap. At least one
        // frame: a cache smaller than the frame it is asked to hold would evict it
        // immediately and make the miss path pointless.
        //
        // An UNKNOWN budget (0) gets one frame, not the cap: the budget is
        // unknown precisely when the platform could not report physical memory,
        // which is the worst possible moment to reserve gigabytes for a cache.
        const double photo_bytes = 3.0 * std::max(1.0, input.photo_cells);
        const double flight = photo_bytes * static_cast<double>(std::max(1, input.camera_count));
        const double remaining =
            input.budget_bytes != 0
                ? std::max(0.0, static_cast<double>(input.budget_bytes) - fixed)
                : 0.0;
        const double share = kPhotoCacheBudgetFraction * remaining;
        std::uint64_t cache = static_cast<std::uint64_t>(
            std::min(share, std::min(flight, static_cast<double>(kPhotoCacheMaxBytes))));
        // A flight the cache cannot hold is served from the spill, whose tile cache
        // only has to cover the crops the next few windows read; bytes above that
        // buy nothing and are resident for the whole run.
        if (flight > static_cast<double>(cache)) {
            const int busiest =
                input.camera_boxes.empty()
                    ? std::max(1, input.camera_count)
                    : std::max(1, max_window_cameras(static_cast<int>(width),
                                                     static_cast<int>(height), side,
                                                     out.margin_cells, out.columns, out.rows,
                                                     input.camera_boxes));
            const double crop_cells =
                std::min(std::max(1.0, input.photo_cells), static_cast<double>(window_cells));
            const double working_set =
                kPhotoCacheWorkingSetFraction * 3.0 * crop_cells * static_cast<double>(busiest);
            cache = std::min(cache, static_cast<std::uint64_t>(std::ceil(working_set)));
        }
        cache = std::max(cache, static_cast<std::uint64_t>(std::ceil(photo_bytes)));
        out.photo_cache_bytes = cache;
        out.estimated_peak_bytes = fixed + static_cast<double>(cache);
        return out;
    };

    // One piece: the whole grid fits the budget, so keep exactly the previous
    // behaviour (one block, no margin, no photo cache, no re-indexing) and the
    // output stays byte-identical. This is the path every small raster takes.
    if (input.forced_block_cells <= 0 && input.budget_bytes == 0) {
        plan.block_cells = 0;
        plan.levels = -1;
        // Exactly one decoded frame resident, as the single-piece code has
        // always held: the cache reuses it across the one block only.
        plan.photo_cache_bytes =
            static_cast<std::uint64_t>(std::ceil(3.0 * std::max(1.0, input.photo_cells)));
        plan.estimated_peak_bytes =
            std::max(estimate_peak_bytes(output_cells, whole_footprint, input.has_node_map,
                                         input.photo_cells, input.ghosting_filter,
                                         input.seam_merge),
                     colour_peak + static_cast<double>(plan.photo_cache_bytes)) +
            surface_resident;
        plan.estimated_window_bytes = plan.estimated_peak_bytes;
        plan.estimated_fill_bytes = input.fill_holes
                                        ? estimate_fill_holes_peak_bytes(
                                              output_cells, input.texture_fill)
                                        : 0.0;
        return plan;
    }
    if (input.forced_block_cells <= 0) {
        const double whole = estimate_peak_bytes(output_cells, whole_footprint,
                                                 input.has_node_map, input.photo_cells,
                                                 input.ghosting_filter, input.seam_merge);
        const std::uint64_t one_frame =
            static_cast<std::uint64_t>(std::ceil(3.0 * std::max(1.0, input.photo_cells)));
        // The colour pass runs first and holds the cache, so it is a real
        // candidate for the one-piece run's peak, not only for a blocked one.
        const double whole_with_colour =
            std::max(whole, colour_peak + static_cast<double>(one_frame)) + surface_resident;
        if (whole_with_colour <= static_cast<double>(input.budget_bytes)) {
            plan.block_cells = 0;
            plan.levels = -1;
            plan.photo_cache_bytes = one_frame;
            plan.estimated_peak_bytes = whole_with_colour;
            plan.estimated_window_bytes = whole_with_colour;
            plan.estimated_fill_bytes =
                input.fill_holes
                    ? estimate_fill_holes_peak_bytes(output_cells, input.texture_fill)
                    : 0.0;
            return plan;
        }
    }

    if (input.forced_block_cells > 0) {
        // An explicit override is honoured as given (a test or an expert knob);
        // the margin, the pyramid depth and the estimate still follow the same
        // rules so the result is well defined.
        return plan_for_side(input.forced_block_cells);
    }

    // Automatic: the LARGEST side whose estimate fits the budget. The budget
    // (platform::memory_budget_bytes) already reserves headroom for the rest of
    // the process, so no further fraction is taken here: a machine with the RAM
    // does fewer, bigger blocks, which is strictly better -- a block's margin
    // overhead grows with its perimeter while its interior grows with its area.
    // A store-backed run holds no grid-sized output, so it can afford blocks one
    // step smaller: the window (block + margin) is what bounds its memory.
    const int min_side = input.store_backed_output ? kMinStoreBlockCells : kMinBlockCells;
    for (int side = kMaxBlockCells; side >= min_side; side /= 2) {
        OrthoBlockPlan candidate = plan_for_side(side);
        if (candidate.estimated_peak_bytes <= static_cast<double>(input.budget_bytes)) {
            return candidate;
        }
    }

    // No block of the usual sizes fits. Before the caller coarsens the cell,
    // try smaller blocks: a window is the block plus two margins, so a smaller
    // block shrinks every window-proportional term. Reached only by a run that
    // would otherwise coarsen or refuse, so a run that fitted is unchanged.
    for (int side = min_side / 2; side >= kMinLastResortBlockCells; side /= 2) {
        OrthoBlockPlan candidate = plan_for_side(side);
        if (candidate.estimated_peak_bytes <= static_cast<double>(input.budget_bytes)) {
            return candidate;
        }
    }

    // Even the smallest block does not fit at this resolution: the caller falls
    // back to coarsening the cell (the estimator's last resort).
    plan = plan_for_side(min_side);
    plan.coarsened = true;
    return plan;
}

}  // namespace

OrthoBlockPlan plan_ortho_blocks(const OrthoBlockPlanInput& input) {
    OrthoBlockPlan plan = plan_ortho_blocks_impl(input, input.bounded_colour_depth);
    plan.estimated_surface_bytes = std::max(0.0, input.surface_resident_bytes);
    plan.estimated_colour_bytes =
        input.colour_correction
            ? estimate_colour_pass_peak_bytes(
                  input.camera_count,
                  input.bounded_colour_depth
                      ? static_cast<double>(colour_pass_overlap_depth(
                            input.grid_width, input.grid_height, input.camera_boxes,
                            input.camera_count))
                      : static_cast<double>(input.camera_count)) +
                  std::max(0.0, input.colour_surface_bytes)
            : 0.0;
    return plan;
}

namespace ortho {
namespace {

/// Where the ray `origin + s * direction` first meets `height`, or nullopt.
///
/// The march steps down the ray in strides of `stride_metres`, comparing against
/// the height sampled at each point: cheap, accurate to one stride, far below
/// the tolerance a cell size needs. A ray that starts inside the terrain (an
/// oblique camera on a slope) is accepted at once.
std::optional<Eigen::Vector3d> march_to_surface(const SurfaceHeight& height,
                                                const Eigen::Vector3d& origin,
                                                const Eigen::Vector3d& direction,
                                                double stride_metres,
                                                double lowest_surface_metres) {
    if (!(stride_metres > 0.0) || !std::isfinite(stride_metres)) {
        return std::nullopt;
    }
    double lowest = lowest_surface_metres;
    if (!std::isfinite(lowest)) {
        // Probe the surface around the camera's ground track. A mapping camera
        // points down, so the surface is below it: `drop` is how far the ray can
        // fall before it is certainly past the terrain.
        lowest = origin.z();
        bool probed = false;
        for (const double dx : {-1.0, 0.0, 1.0}) {
            for (const double dy : {-1.0, 0.0, 1.0}) {
                const double h = height(origin.x() + dx * stride_metres,
                                        origin.y() + dy * stride_metres);
                if (std::isfinite(h)) {
                    lowest = std::min(lowest, h);
                    probed = true;
                }
            }
        }
        if (!probed) {
            return std::nullopt;  // nothing sampled below the camera
        }
    }
    const double drop = std::max(0.0, origin.z() - lowest);
    // sec(incidence) is capped at 1 / 0.15 below, so the ray can travel at most
    // ~6.7 * drop; 8 + one stride is a safe bound and keeps the loop finite when
    // the ray leaves the surface entirely.
    const double limit = 8.0 * drop + stride_metres;

    for (double s = 0.0; s <= limit; s += stride_metres) {
        const Eigen::Vector3d p = origin + s * direction;
        const double ground = height(p.x(), p.y());
        if (!std::isfinite(ground)) {
            continue;  // off the DEM or a hole: keep marching
        }
        if (p.z() <= ground) {
            return p;  // reached the surface
        }
    }
    return std::nullopt;
}

}  // namespace

int choose_decode_denominator(double cell_metres, double finest_ground_pixel) {
    if (!(cell_metres > 0.0) || !(finest_ground_pixel > 0.0) || !std::isfinite(cell_metres) ||
        !std::isfinite(finest_ground_pixel)) {
        return 1;
    }
    // Keep a 4x margin: a decoded pixel is at most a QUARTER of an output cell.
    // A decoded pixel about the size of the cell is blurred twice (the DCT
    // downscale, then the rectifier's bilinear read at an arbitrary phase), so
    // the ortho softens; the margin leaves the bilinear read room to interpolate
    // without losing detail. The quality benchmark showed a measurable softening
    // even at a half-cell pixel, so the margin is a quarter cell.
    const double ratio = cell_metres / finest_ground_pixel;
    int denom = 1;
    for (const int candidate : {2, 4, 8}) {
        if (4.0 * static_cast<double>(candidate) <= ratio) {
            denom = candidate;
        }
    }
    return denom;
}

double surface_height_percentile(const GeoRaster<float>& surface, float nodata,
                                 double fraction) {
    if (!(fraction >= 0.0) || !(fraction <= 1.0) || !std::isfinite(fraction)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    // Bound the work on a large DEM: take every k-th cell so at most ~1e6
    // samples are collected. A stride of 1 (a small raster) keeps every cell.
    constexpr std::size_t kMaxSamples = 1000000;
    const std::size_t cells = surface.data.size();
    const std::size_t stride = cells > kMaxSamples ? (cells + kMaxSamples - 1) / kMaxSamples : 1;
    std::vector<double> samples;
    samples.reserve(cells / stride + 1);
    for (std::size_t i = 0; i < cells; i += stride) {
        const float h = surface.data[i];
        if (h == nodata || std::isnan(h)) {
            continue;
        }
        samples.push_back(static_cast<double>(h));
    }
    if (samples.empty()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    // The index of the requested percentile in the sorted order. Clamp so a
    // fraction of 1.0 lands on the last sample rather than one past it.
    const std::size_t rank = static_cast<std::size_t>(
        std::min<double>(fraction * static_cast<double>(samples.size() - 1),
                         static_cast<double>(samples.size() - 1)));
    std::nth_element(samples.begin(), samples.begin() + static_cast<std::ptrdiff_t>(rank),
                     samples.end());
    return samples[rank];
}

double median_ground_sample_distance(const std::vector<FootprintCamera>& cameras,
                                     const SurfaceHeight& height, double stride_metres,
                                     double lowest_surface_metres) {
    if (!height) {
        return 0.0;
    }
    std::vector<double> gsds;
    gsds.reserve(cameras.size());
    for (const FootprintCamera& camera : cameras) {
        if (!(camera.focal_px > 0.0)) {
            continue;
        }
        const Eigen::Vector3d direction = camera.direction.normalized();
        const std::optional<Eigen::Vector3d> hit =
            march_to_surface(height, camera.centre, direction, stride_metres,
                             lowest_surface_metres);
        if (!hit.has_value()) {
            continue;
        }
        // Slant range from the optical centre to the ground point.
        const double range = (*hit - camera.centre).norm();
        if (!(range > 0.0)) {
            continue;
        }
        // The image pixel's linear size perpendicular to the optical axis.
        const double per_pixel = range / camera.focal_px;
        // Incidence: the angle between the looking direction and the surface
        // normal (the plane frame's up). The gravity-aligned vertical is the
        // normal a terrain model is written against, and using it keeps the
        // measurement independent of how noisy a local DEM gradient would be.
        const double cos_incidence = std::abs(direction.z());
        if (!(cos_incidence > 0.15)) {
            continue;  // grazing: the footprint is unbounded
        }
        // The footprint grows by sec(incidence) along the line of sight; a cell
        // that has to hold one ground sample per pixel must cover that axis.
        const double gsd = per_pixel / cos_incidence;
        if (std::isfinite(gsd) && gsd > 0.0) {
            gsds.push_back(gsd);
        }
    }
    if (gsds.empty()) {
        return 0.0;
    }
    return round_sig3(median_of(std::move(gsds)));
}

}  // namespace ortho

namespace {
std::mutex g_block_stats_mutex;
OrthoBlockRunStats g_block_stats;
}  // namespace

namespace {

/// The seam labels of a resumable run, saved beside the progress file: the number of
/// blocks complete when it was taken, the grid size, then each row as runs of
/// (end column, camera id). Everything is little-endian 32-bit.
constexpr char kLabelSnapshotMagic[4] = {'A', 'L', 'B', '1'};

void put_u32(std::ostream& out, std::uint32_t value) {
    char bytes[4];
    for (int i = 0; i < 4; ++i) {
        bytes[i] = static_cast<char>((value >> (8 * i)) & 0xFFU);
    }
    out.write(bytes, 4);
}

/// Write `labels` (taken after `blocks_complete` blocks) to `file`, replacing it only
/// once the new copy is complete.
void save_label_snapshot(const fs::path& file, int blocks_complete,
                         const RunLengthLabels& labels) {
    fs::path temporary = file;
    temporary += ".tmp";
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw Error("BuildOrthomosaic: cannot write '" + temporary.string() + "'");
        }
        out.write(kLabelSnapshotMagic, 4);
        put_u32(out, static_cast<std::uint32_t>(blocks_complete));
        put_u32(out, static_cast<std::uint32_t>(labels.width()));
        put_u32(out, static_cast<std::uint32_t>(labels.height()));
        std::vector<std::int32_t> row(static_cast<std::size_t>(labels.width()));
        std::vector<std::pair<std::uint32_t, std::int32_t>> runs;
        for (int y = 0; y < labels.height(); ++y) {
            labels.read_row(y, 0, labels.width(), row.data());
            runs.clear();
            for (int x = 0; x < labels.width(); ++x) {
                if (!runs.empty() && runs.back().second == row[static_cast<std::size_t>(x)]) {
                    runs.back().first = static_cast<std::uint32_t>(x + 1);
                } else {
                    runs.emplace_back(static_cast<std::uint32_t>(x + 1),
                                      row[static_cast<std::size_t>(x)]);
                }
            }
            put_u32(out, static_cast<std::uint32_t>(runs.size()));
            for (const auto& run : runs) {
                put_u32(out, run.first);
                put_u32(out, static_cast<std::uint32_t>(run.second));
            }
        }
        out.flush();
        if (!out) {
            throw Error("BuildOrthomosaic: cannot write '" + temporary.string() + "'");
        }
    }
    std::error_code ec;
    fs::rename(temporary, file, ec);
    if (ec) {
        throw Error("BuildOrthomosaic: cannot replace '" + file.string() + "': " + ec.message());
    }
}

/// Read a snapshot written for a `width` x `height` grid into `labels`. Returns the
/// number of blocks it was taken after, or -1 when the file is missing, damaged or for
/// another grid (`labels` is then left empty).
int load_label_snapshot(const fs::path& file, int width, int height, RunLengthLabels& labels) {
    std::ifstream in(file, std::ios::binary);
    if (!in) {
        return -1;
    }
    const std::vector<char> bytes((std::istreambuf_iterator<char>(in)),
                                  std::istreambuf_iterator<char>());
    std::size_t at = 0;
    const auto get_u32 = [&](std::uint32_t& value) {
        if (at + 4 > bytes.size()) {
            return false;
        }
        value = 0;
        for (int i = 0; i < 4; ++i) {
            value |= static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[at + static_cast<std::size_t>(i)]))
                     << (8 * i);
        }
        at += 4;
        return true;
    };
    if (bytes.size() < 16 || std::memcmp(bytes.data(), kLabelSnapshotMagic, 4) != 0) {
        return -1;
    }
    at = 4;
    std::uint32_t blocks = 0;
    std::uint32_t file_width = 0;
    std::uint32_t file_height = 0;
    if (!get_u32(blocks) || !get_u32(file_width) || !get_u32(file_height) ||
        static_cast<int>(file_width) != width || static_cast<int>(file_height) != height) {
        return -1;
    }
    RunLengthLabels restored(width, height, -1);
    std::vector<std::int32_t> row(static_cast<std::size_t>(width));
    for (int y = 0; y < height; ++y) {
        std::uint32_t run_count = 0;
        if (!get_u32(run_count) || run_count == 0 || run_count > static_cast<std::uint32_t>(width)) {
            return -1;
        }
        std::uint32_t start = 0;
        for (std::uint32_t r = 0; r < run_count; ++r) {
            std::uint32_t end = 0;
            std::uint32_t label = 0;
            if (!get_u32(end) || !get_u32(label) || end <= start ||
                end > static_cast<std::uint32_t>(width)) {
                return -1;
            }
            std::fill(row.begin() + static_cast<std::ptrdiff_t>(start),
                      row.begin() + static_cast<std::ptrdiff_t>(end),
                      static_cast<std::int32_t>(label));
            start = end;
        }
        if (start != static_cast<std::uint32_t>(width)) {
            return -1;
        }
        restored.write_row(y, 0, width, row.data());
    }
    labels = std::move(restored);
    return static_cast<int>(blocks);
}

}  // namespace

void record_block_run_stats(std::size_t total, std::size_t reused, std::size_t resumed) {
    const std::lock_guard<std::mutex> lock(g_block_stats_mutex);
    const std::size_t all_reused = reused + resumed;
    g_block_stats.blocks_total = total;
    g_block_stats.blocks_reused = all_reused;
    g_block_stats.blocks_resumed = resumed;
    g_block_stats.blocks_processed = total >= all_reused ? total - all_reused : 0;
}

OrthoBlockRunStats last_orthomosaic_block_stats() {
    const std::lock_guard<std::mutex> lock(g_block_stats_mutex);
    return g_block_stats;
}

void BuildOrthomosaicTask::declare_params(Params& params) const {
    // Names follow Metashape's public buildOrthomosaic() Python API;
    // the accepted values, defaults and the true-ortho implementation are ours.
    ParamSpec surface_data{"surface_data", ParamType::String, std::string("elevation"),
                           "Surface the ortho is projected on: \"elevation\" (the chunk DEM), "
                           "\"model\" (a DSM rasterised from the mesh) or \"point_cloud\" "
                           "(a DSM built from the dense cloud)."};
    surface_data.choices = {"elevation", "model", "point_cloud"};
    params.declare(surface_data);

    ParamSpec blending_mode{"blending_mode", ParamType::String, std::string("mosaic"),
                            "How camera tiles combine: \"mosaic\" (multiresolution spline), "
                            "\"average\" (score-weighted mean) or \"disabled\" (seam labels "
                            "as-is)."};
    blending_mode.choices = {"mosaic", "average", "disabled"};
    params.declare(blending_mode);

    params.declare({"fill_holes", ParamType::Bool, true,
                    "Fill interior nodata holes of the colour image from the surroundings."});
    ParamSpec hole_fill_method{
        "hole_fill_method", ParamType::String, std::string("smooth"),
        "How fill_holes completes interior holes: \"smooth\" (natural-neighbour "
        "interpolation, the default) or \"texture\" (exemplar completion that copies texture "
        "from the valid surroundings, for grass, gravel or roofs where a smooth patch is "
        "visibly wrong). Texture runs the smooth fill first as its initialisation and "
        "fallback."};
    hole_fill_method.choices = {"smooth", "texture"};
    params.declare(hole_fill_method);
    params.declare({"refine_seamlines", ParamType::Bool, true,
                    "Optimise the seam paths (alpha-expansion). False takes the per-cell "
                    "best-score camera, seams visible where the score steps."});
    params.declare({"ghosting_filter", ParamType::Bool, false,
                    "Remove moving objects (cars, people, transient shadows) seen by only "
                    "a minority of overlapping views. At several scales each cell is "
                    "compared against the per-channel median of the cameras valid there; "
                    "a camera more than a robust (MAD) distance from that consensus has its "
                    "cells marked deviant, and the seam labeller pays to avoid them "
                    "(average blending also drops them). Needs at least three overlapping "
                    "views for a majority to exist. Off by default pending the quality "
                    "benchmark."});
    params.declare({"gpu_blend", ParamType::Bool, false,
                    "Run the mosaic blend's pyramid work on the GPU. Off by default: the CPU "
                    "path is the reference and its output is unchanged. The GPU result agrees "
                    "with it to a few grey levels (float summation order differs), and any "
                    "device failure falls back to the CPU. Only affects blending_mode "
                    "\"mosaic\"."});
    params.declare({"multiband", ParamType::Bool, false,
                    "Also rectify and blend every band of a multiband TIFF source, storing "
                    "16-bit bands on the orthomosaic (see Orthomosaic.band_count). Off by "
                    "default, so an ordinary RGB/grey run is byte-identical. The bands reuse "
                    "the display mosaic's geometry, seam labels and blend weights; colour "
                    "correction and the ghosting filter apply only to the display mosaic. "
                    "Refused when the cameras are not multiband TIFFs, and for float-band "
                    "sources."});
    ParamSpec seam_gradient_weight{"seam_gradient_weight", ParamType::Float, 0.0,
                                   "Weight of the gradient-matching seam term; 0 = off"};
    seam_gradient_weight.minimum = 0.0;
    params.declare(seam_gradient_weight);
    ParamSpec seam_min_region{
        "seam_min_region", ParamType::Int, std::int64_t{0},
        "Merge seam label regions smaller than this many cells into a neighbour; 0 = off. "
        "Known interaction: when ghosting_filter is also on, the merge decision looks only at "
        "the labels and a neighbouring camera, not at the per-camera deviant masks, so an "
        "island that the ghost pass cut out can be relabelled onto a deviant camera. Fixing "
        "that is deferred; if it matters, enable only one of the two features at a time."};
    seam_min_region.minimum = std::int64_t{0};
    params.declare(seam_min_region);
    ParamSpec color_correction{"color_correction", ParamType::String, std::string("affine"),
                               "Per-camera colour compensation applied before seams are chosen: "
                               "\"affine\" (default: a multiplier and an offset per camera per "
                               "channel, solved jointly over surface points several cameras see, "
                               "robustly, so a contrast difference is removed too), \"gain\" (one "
                               "brightness multiplier per camera per channel, Brown & Lowe 2007 "
                               "section 6) or \"none\" (the old uncorrected product). Affine is "
                               "the default because it visibly reduces the seam colour step; a "
                               "model that cannot be solved (one camera, no overlap, too few "
                               "samples) falls back to identity with an info log, so a "
                               "single-camera orthomosaic still works. A Bool from an older "
                               "project file is still read (true selects \"gain\", false "
                               "\"none\")."};
    color_correction.choices = {"none", "gain", "affine"};
    params.declare(color_correction);

    ParamSpec resolution{"resolution", ParamType::Float, 0.0,
                         "Output cell size in the output CRS's own units: metres for a "
                         "projected CRS, DEGREES for a geographic one. 0 selects the true "
                         "ground sample distance seen at each camera's image centre (median "
                         "over the enabled cameras, oblique flights included), converted to "
                         "those units and never finer than 1/8 of the surface cell."};
    resolution.minimum = 0.0;
    params.declare(resolution);

    ParamSpec projection{"projection", ParamType::Int, std::int64_t{0},
                         "Requested output EPSG code. 0 means the DEM's own; a differing "
                         "request REPROJECTS the surface once and BUILDS the mosaic in that "
                         "CRS (with surface_data=\"model\" the DSM is rasterised there "
                         "directly), so the stored orthomosaic is in the requested CRS. "
                         "Setting `projection` and `crs` to disagreeing values is an "
                         "error."};
    projection.minimum = std::int64_t{0};
    params.declare(projection);

    params.declare({"crs", ParamType::String, std::string{},
                    "Requested output coordinate system as \"EPSG:<code>\", a PROJ string "
                    "or WKT. Empty uses `projection`; when both are set they must agree."});

    params.declare({"label", ParamType::String, std::string{},
                    "Label for the new orthomosaic asset. Empty selects "
                    "\"Orthomosaic <n>\". Each run creates a new asset."});

    ParamSpec block_size{"block_size", ParamType::Int, std::int64_t{0},
                         "Side of one processing block in output cells. 0 chooses the largest "
                         "power-of-two side (512..4096) whose estimated peak fits half the "
                         "memory budget, and processes the whole grid in one piece when even "
                         "that fits. The result is the same product either way; this exists "
                         "to bound memory on very large sites."};
    block_size.minimum = std::int64_t{0};
    params.declare(block_size);

    ParamSpec out_of_core{
        "out_of_core", ParamType::String, std::string("auto"),
        "Where the assembled orthomosaic lives while it is built. \"off\" keeps the RGBA "
        "grid in memory (the previous behaviour, byte for byte). \"on\" writes each block's "
        "result to an on-disk tiled store, so the product is never held as one grid-sized "
        "buffer; the block loop, the seam pinning and the blend are unchanged. \"auto\" "
        "switches on only when the whole-grid working set exceeds a quarter of the memory "
        "budget. Not supported together with multiband or hole_fill_method=\"texture\" "
        "(\"on\" refuses them, \"auto\" stays in memory)."};
    out_of_core.choices = {"auto", "off", "on"};
    params.declare(out_of_core);
    ParamSpec band_rows{"band_rows", ParamType::Int, std::int64_t{0},
                        "out_of_core: block side in cells when the whole grid fits the "
                        "memory budget (0 chooses the largest power-of-two side that fits, "
                        "up to one block over the grid; an explicit multiple of 64 in "
                        "[64, 4096] forces that side). Each block is processed with a margin "
                        "that covers the blend pyramid's support, so a smaller side costs "
                        "time, not quality."};
    band_rows.minimum = std::int64_t{0};
    params.declare(band_rows);
    params.declare({"resume", ParamType::Bool, false,
                    "Make an interrupted out-of-core build resumable. The output store, the "
                    "seam labels (saved every 32 blocks and when the run is cancelled) and a "
                    "progress file live in a scratch folder named after the project, the task "
                    "and these settings; a cancelled or killed run leaves the folder and a "
                    "later run with resume on continues at the first unfinished block, "
                    "producing the same bytes as an uninterrupted run. A kill inside the "
                    "final hole fill or while a block is being written restarts the build. "
                    "A run that is not out of core does not resume. A successful run leaves "
                    "no progress file. Off by default."});

    params.declare({"seamlines_layer", ParamType::String, std::string{},
                    "Name of a shape layer (normally \"seamlines\") whose hand-drawn shapes "
                    "are hard seam constraints: a polygon with a `camera` attribute assigns "
                    "its interior to that camera, a polyline with `left_camera` / "
                    "`right_camera` pins a seam along itself. Shapes BuildSeamlines wrote "
                    "(generated=BuildSeamlines) are results and are ignored. Empty = off."});
    ParamSpec seamlines_base{
        "seamlines_base", ParamType::Int, std::int64_t{-1},
        "Id of an existing orthomosaic on the same grid to EDIT: seams farther than "
        "seamlines_edit_radius cells from every constraint keep that orthomosaic's labels "
        "and the blocks no constraint reaches are copied from it, so only the affected "
        "blocks are rectified and re-blended. -1 = rebuild everything. Needs "
        "seamlines_layer. Keep blending, colour and hole-fill settings the same as the "
        "base's run."};
    seamlines_base.minimum = std::int64_t{-1};
    params.declare(seamlines_base);
    ParamSpec seamlines_radius{
        "seamlines_edit_radius", ParamType::Int, std::int64_t{16},
        "With seamlines_base: how far (cells) around a constraint the seams may move."};
    seamlines_radius.minimum = std::int64_t{0};
    seamlines_radius.maximum = std::int64_t{4096};
    params.declare(seamlines_radius);
    params.declare({"update_cameras", ParamType::StringList, std::vector<std::string>{},
                    "With seamlines_base: ids of cameras that changed since the base was "
                    "built. Blocks those cameras reach are re-rectified and re-blended "
                    "(the seams there are free to move); the rest is copied. Blocks whose "
                    "base labels name a camera that is no longer enabled are re-solved "
                    "regardless. Used by UpdateOrthomosaic."});
    params.declare({"seamlines_release", ParamType::Bool, false,
                    "With seamlines_layer: the layer's shapes only mark where the seams may "
                    "move; they are not enforced. Used by ResetOrthomosaic."});
    params.declare({"seam_roof_edges", ParamType::Bool, false,
                    "Pull seams onto DEM discontinuities (building walls and roof borders; "
                    "see roof_gradient_threshold) with a full-resolution seam pass. Off by "
                    "default."});
    params.declare({"roof_edge_interpolation", ParamType::Bool, false,
                    "Straighten building tops in the working copy of the DEM the "
                    "orthorectifier uses (a plane per roof face, cut at the walls). The "
                    "stored DEM is not changed. Off by default."});
    ParamSpec roof_gradient{
        "roof_gradient_threshold", ParamType::Float, 0.5,
        "Rise per horizontal metre above which a DEM cell is a roof edge, for "
        "seam_roof_edges and roof_edge_interpolation."};
    roof_gradient.minimum = 0.0;
    params.declare(roof_gradient);
    ParamSpec visibility{"visibility", ParamType::String, std::string("surface"),
                         "\"surface\" (default) hides a ground point behind the surface "
                         "raster only; \"mesh\" also hides it behind any triangle of the "
                         "chunk's mesh, so walls and overhangs a height field lacks still "
                         "occlude. Needs a mesh."};
    visibility.choices = {"surface", "mesh"};
    params.declare(visibility);

    // Internal A/B switch for the label-first path. Not documented to users: it
    // exists so tests can run the previous "rectify every camera over the whole
    // window" path and compare the two products.
    params.declare({"label_first", ParamType::Bool, true,
                    "Internal: choose seams at a coarse level and rectify each camera only "
                    "near its region (true, the default) or rectify every camera over the "
                    "whole window (false). For A/B tests only."});
}

std::vector<Stage> BuildOrthomosaicTask::stages() const {
    // "color_correction" only runs when the parameter is set; it is its own
    // stage so the coarse whole-flight pass does not rewind the initialize bar.
    return {Stage{"initialize", 0}, Stage{"color_correction", 0}, Stage{"rectify", 0},
            Stage{"seamlines", 0}, Stage{"blend", 0}, Stage{"finalize", 0}};
}

void BuildOrthomosaicTask::apply(Document& document, Params& params,
                                 const Progress& progress) {
    // std::length_error is what a vector whose size exceeds max_size() throws
    // (and what an impossible resize throws before it ever asks for memory), so
    // it belongs to the same "this run cannot fit" story as bad_alloc: both mean
    // the request outgrew what this process can hold, not that the document is
    // malformed. Catch them together.
    try {
        run(document, params, progress);
    } catch (const std::bad_alloc&) {
        // The guard below rejects a run it can PREDICT will not fit; this catches
        // the cases it cannot (a footprint far larger than the bound, another
        // process eating the machine). Same advice, same style, and the previous
        // orthomosaic is untouched because nothing was committed.
        throw ValueError(
            "BuildOrthomosaic ran out of memory. Set a coarser resolution (the "
            "default follows the ground sample distance; try 2-4x that), or close "
            "other applications and retry.");
    } catch (const std::length_error&) {
        throw ValueError(
            "BuildOrthomosaic ran out of memory. Set a coarser resolution (the "
            "default follows the ground sample distance; try 2-4x that), or close "
            "other applications and retry.");
    }
}

void BuildOrthomosaicTask::run(Document& document, Params& params,
                               const Progress& progress) {
    progress.update("initialize", 0.0);
    const ResolvedOptions options = resolve_options(params);
    const std::string asset_label = params.get_string("label");

    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("BuildOrthomosaic needs an active chunk");
    }
    // Read through a CONST view: the non-const legacy accessor would lazily
    // create an empty elevation asset on a chunk that has none.
    const Chunk& source_chunk = *chunk;

    // -- the surface the rays are projected on -------------------------------
    // The DEM is the ortho's ground truth in every mode: its extent defines the
    // output grid, and its projection defines the plane frame. For
    // surface "model" a DSM is rasterised from the mesh into the same frame at
    // the ortho resolution and used in its place.
    const Elevation& dem = source_chunk.elevation();
    if (options.mesh_visibility && source_chunk.model().empty()) {
        throw ValueError("BuildOrthomosaic: visibility=\"mesh\" needs a mesh; run BuildModel "
                         "first");
    }
    if (options.surface == "elevation" && dem.empty()) {
        throw ValueError("BuildOrthomosaic: the chunk has no elevation model; run BuildDem "
                         "first or use surface_data=\"model\" or "
                         "\"point_cloud\"");
    }
    progress.update("initialize", 0.2);

    // Every enabled camera with a pose and an image path; the photographs are
    // decoded one at a time inside the rectify loop.
    std::vector<CameraEntry> cameras = collect_cameras(document, *chunk);
    if (cameras.empty()) {
        throw ValueError("BuildOrthomosaic: no enabled camera with a pose and an image");
    }

    // -- opt-in multiband ----------------------------------------------------
    // When `multiband` is set, every camera's photograph must be a multiband
    // TIFF (2..8 bands, 8- or 16-bit integer). The band count and bit depth are
    // read from the header once; a float-band source is refused for now, and a
    // non-multiband source is refused with a clear message rather than silently
    // producing an empty band set.
    int band_count = 0;
    int band_bits = 16;
    if (options.multiband) {
        for (CameraEntry& entry : cameras) {
            BandImageInfo info;
            try {
                info = read_band_image_info(entry.image_path);
            } catch (const ProjectIOError& error) {
                throw ValueError("BuildOrthomosaic: multiband needs multiband TIFF sources, but "
                                 "camera " +
                                 std::to_string(entry.camera_id) + " is not a readable TIFF (" +
                                 std::string(error.what()) + ")");
            }
            if (info.bands < 2) {
                throw ValueError("BuildOrthomosaic: multiband needs multiband TIFF sources, but "
                                 "camera " +
                                 std::to_string(entry.camera_id) + " has " +
                                 std::to_string(info.bands) + " band(s)");
            }
            if (info.is_float) {
                throw ValueError("BuildOrthomosaic: multiband does not support float-band "
                                 "sources yet (camera " +
                                 std::to_string(entry.camera_id) + ")");
            }
            if (band_count == 0) {
                band_count = info.bands;
                band_bits = info.bits;
            } else if (info.bands != band_count) {
                throw ValueError("BuildOrthomosaic: multiband sources disagree on the band "
                                 "count (camera " +
                                 std::to_string(entry.camera_id) + " has " +
                                 std::to_string(info.bands) + ", expected " +
                                 std::to_string(band_count) + ")");
            }
            // The display mosaic decodes band 0 as grey: the whole-image decode
            // rejects a TIFF with more than four samples, and the bands carry
            // the real data anyway.
            entry.display_channel = 0;
        }
        if (Log::enabled(LogLevel::Info)) {
            log(LogLevel::Info) << "BuildOrthomosaic: multiband " << band_count << " bands at "
                                << band_bits << " bits";
        }
    }
    progress.update("initialize", 0.5);

    // The plane frame: the DEM's when it records a CRS,
    // unless the run requests a DIFFERENT one — then the DEM surface is
    // reprojected into that CRS once up front and the mosaic is built there
    // directly, so the photographs are sampled in the requested projection
    // exactly once (no build-then-reproject double resampling of the colours).
    // A DEM without a recorded CRS (an older project, or a DSM-only run) falls
    // back to the requested CRS, then to the auto-UTM / local rule.
    elevation::SurfaceFrame frame;
    if (!dem.empty() && dem.crs.is_set()) {
        frame = elevation::for_options(*chunk, dem.crs);
    } else {
        frame = elevation::for_options(*chunk, options.crs);
    }
    if (Log::enabled(LogLevel::Info) && options.crs.is_set() && options.crs.epsg != 0 &&
        options.crs.epsg != frame.epsg()) {
        log(LogLevel::Info) << "BuildOrthomosaic: the DEM is in EPSG " << frame.epsg()
                            << "; the requested EPSG " << options.crs.epsg
                            << " reprojects the surface and the mosaic is built there";
    }

    // -- the surface raster and the output grid ------------------------------
    // A store-backed DEM is not copied into one raster when every consumer of
    // the surface can read it window by window: the run then keeps only the DEM's
    // grid in `surface` (no heights) and takes its statistics by streaming the
    // store, its automatic cell from a small tile cache and each processing
    // block's heights from a window read (see StreamedSurfaceWindows). The
    // whole-surface consumers -- reprojecting the DEM into another CRS, a mesh or
    // cloud surface and roof-edge work -- still need the full raster and
    // materialise it as before. The per-camera colour model needs random access
    // to the DEM too, but only once, before the first block: it works on a
    // temporary whole copy (and a pyramid of it) that is freed before the block
    // loop, so the run does not hold the DEM for its whole length.
    const bool reprojects_surface = !dem.empty() && dem.crs.is_set() && options.crs.is_set() &&
                                    frame.epsg() != options.crs.epsg;
    const bool streamed_surface = dem.store_backed() && options.surface == "elevation" &&
                                  !reprojects_surface && !options.roof_edge_interpolation &&
                                  !options.seam_roof_edges;
    GeoRaster<float> surface;
    if (streamed_surface) {
        surface.grid = dem.raster.grid;
        surface.channels = 1;
    } else {
        surface = dem.full_raster();
    }
    float surface_nodata = dem.nodata;
    // The DTO naming the surface's CRS, so a model-surface DSM is rasterised
    // into the same plane the frame uses.
    CRS surface_crs = dem.empty() ? options.crs : dem.crs;

    // A "model" surface is a DSM rasterised from the mesh BELOW, into the frame
    // the request chose (`surface_crs`); the DEM copy made here is discarded
    // there. Reprojecting it first would cost a whole-grid resample for a
    // raster nothing reads, so in that mode the frame moves and the DSM carries
    // the requested plane, with no DEM reprojection at all. The DEM copy is
    // blanked too: it is in the OLD plane, so measuring the automatic cell on
    // it would read the wrong coordinates. The DSM supplies that measurement
    // below, exactly as it does for a run with no DEM.
    if (options.surface != "elevation" && !dem.empty() && dem.crs.is_set() &&
        options.crs.is_set() && frame.epsg() != options.crs.epsg) {
        surface = GeoRaster<float>{};
        surface_crs = options.crs;
        frame = elevation::for_options(*chunk, options.crs);
        progress.update("initialize", 0.6);
    } else if (!dem.empty() && dem.crs.is_set() && options.crs.is_set() &&
               frame.epsg() != options.crs.epsg) {
        // Build straight in the requested CRS: reproject the DEM surface once
        // (bilinear, nodata-aware) and continue on the result. The photographs
        // are then sampled in the requested projection, so the colours are
        // never resampled — only the surface is, exactly once.
        const crs::CoordinateSystem from = static_cast<crs::CoordinateSystem>(dem.crs);
        const crs::CoordinateSystem to = static_cast<crs::CoordinateSystem>(options.crs);
        const RasterGrid surface_grid =
            suggest_grid(dem.raster.grid, from, to, options.resolution);
        // The surface reprojection holds the DEM AND its result at once. Check
        // that pair against the budget before either exists, so an impossible
        // request fails with an explanation instead of a bare bad_alloc.
        const std::uint64_t budget = core::default_limit_bytes();
        const double needed = 2.0 * static_cast<double>(dem.full_raster().data.size()) *
                              static_cast<double>(sizeof(float));
        if (budget != 0 && needed > static_cast<double>(budget)) {
            throw ValueError(
                "BuildOrthomosaic: not enough memory to reproject the surface (needs ~" +
                platform::format_gb(needed) + " for the source DEM and its reprojected copy, " +
                core::describe_memory_limit() +
                "); build the DEM directly in the requested CRS (BuildDem projection) or "
                "free memory.");
        }
        ReprojectOptions reproject_options;
        reproject_options.nodata_in = dem.nodata;
        reproject_options.nodata_out = dem.nodata;
        surface = reproject(dem.raster, from, to, surface_grid, reproject_options);
        surface_nodata = dem.nodata;
        surface_crs = options.crs;
        frame = elevation::for_options(*chunk, options.crs);
        progress.update("initialize", 0.6);
    }

    // Camera centres in the plane frame (cheap, and the rigorous source of the
    // occlusion march target). For a Local frame to_plane is the identity.
    std::vector<Eigen::Vector3d> plane_centres;
    plane_centres.reserve(cameras.size());
    for (const CameraEntry& camera : cameras) {
        plane_centres.push_back(frame.to_plane(camera.centre_local));
    }

    // -- the automatic output cell -------------------------------------------
    // The default is the true ground sample distance at each camera's image
    // centre on the surface: slant range / (focal_px * cos incidence), the
    // median over the enabled cameras, in metres. It is then converted into the
    // frame's own plane units (a Geographic grid is in degrees) and floored at
    // only ONE EIGHTH of the surface cell, as a sanity check on the measurement.
    // The floor is deliberately not a meaningful fraction of the DEM: the
    // measured GSD is what the user's photographs actually resolve, and a
    // quarter-cell floor overrode it whenever the DEM was coarser than the
    // imagery (a 1 m DEM forced a 0.25 m ortho from 0.4 m pixels).
    //
    // Measuring each camera's footprint on the surface (rather than using
    // "camera height / focal") is what makes an oblique flight come out right:
    // a 45-degree camera photographs a footprint about twice as long along the
    // line of sight as a nadir one at the same height.
    // `sample` reads the surface height at a plane-frame point (the raster's
    // bilinear rule; the nodata sentinel when nothing valid is there) and
    // `lowest` is the surface's lowest finite height; both come from an in-memory
    // raster or from the streamed DEM, so the measurement is the same either way.
    const auto measure_gsd_with =
        [&](const RasterGrid& raster_grid, const std::function<double(double, double)>& sample,
            double lowest, float nodata, double plane_y) {
            const Eigen::Vector2d metres_per_unit = frame.metres_per_plane_unit(plane_y);
            if (!(metres_per_unit.x() > 0.0) || !(metres_per_unit.y() > 0.0)) {
                return 0.0;
            }
            // Work in metres relative to the first camera HORIZONTALLY, so a UTM
            // northing in the millions does not cost precision in the ray march.
            // The vertical stays absolute: it is a height above the surface, not a
            // large offset, and the surface sampler returns the same datum.
            const Eigen::Vector3d origin = plane_centres.front();
            std::vector<ortho::FootprintCamera> metric;
            metric.reserve(cameras.size());
            for (std::size_t i = 0; i < cameras.size(); ++i) {
                const Eigen::Vector3d offset = plane_centres[i] - origin;
                ortho::FootprintCamera camera;
                camera.centre = Eigen::Vector3d(offset.x() * metres_per_unit.x(),
                                                offset.y() * metres_per_unit.y(),
                                                plane_centres[i].z());
                // R^T (0,0,1) is the camera's viewing axis in the chunk-local frame,
                // which is metric: use it unchanged. (The plane's horizontal scale
                // applies to POSITIONS, not to this local-frame direction.)
                camera.direction = cameras[i].R.transpose() * Eigen::Vector3d(0, 0, 1);
                camera.focal_px = cameras[i].calibration.f;
                metric.push_back(camera);
            }
            const ortho::SurfaceHeight height = [&sample, nodata, origin,
                                                 metres_per_unit](double x, double y) {
                const double h = sample(origin.x() + x / metres_per_unit.x(),
                                        origin.y() + y / metres_per_unit.y());
                // The raster's nodata sentinel is a finite number; the march
                // needs NaN so "unknown" is never mistaken for ground.
                return h == static_cast<double>(nodata) ? std::numeric_limits<double>::quiet_NaN()
                                                        : h;
            };
            const double stride =
                std::max(raster_grid.pixel_size_x * metres_per_unit.x(),
                         raster_grid.pixel_size_y * metres_per_unit.y());
            return ortho::median_ground_sample_distance(metric, height, stride, lowest);
        };
    const auto measure_gsd_metres = [&](const GeoRaster<float>& raster, float nodata,
                                        double plane_y) {
        if (raster.empty()) {
            return 0.0;
        }
        // The true surface minimum bounds the ray march, so a camera on a ridge
        // above a valley still finds the ground.
        double lowest = std::numeric_limits<double>::quiet_NaN();
        for (const float h : raster.data) {
            if (h != nodata && std::isfinite(h)) {
                lowest = std::isfinite(lowest) ? std::min(lowest, static_cast<double>(h))
                                               : static_cast<double>(h);
            }
        }
        return measure_gsd_with(
            raster.grid,
            [&raster, nodata](double x, double y) { return sample_grid(raster, nodata, x, y); },
            lowest, nodata, plane_y);
    };
    // The same measurement on the streamed DEM: the minimum by streaming the
    // store once, the samples through a small tile cache.
    const auto measure_streamed_gsd_metres = [&](double plane_y) {
        const StreamedRange range = streamed_height_range(dem, /*finite_only=*/true);
        const double lowest = std::isfinite(range.lowest)
                                  ? range.lowest
                                  : std::numeric_limits<double>::quiet_NaN();
        const StreamedDemCells cells(dem);
        const float nodata = dem.nodata;
        return measure_gsd_with(
            dem.raster.grid,
            [&cells, nodata](double x, double y) { return sample_grid(cells, nodata, x, y); },
            lowest, nodata, plane_y);
    };
    const auto plane_resolution_for = [&frame](double gsd_metres, const RasterGrid& raster_grid,
                                               bool raster_present) {
        const double plane_y =
            raster_present ? raster_grid.pixel_center(0, raster_grid.height / 2).y() : 0.0;
        const Eigen::Vector2d metres_per_unit = frame.metres_per_plane_unit(plane_y);
        const double unit_m = std::max(metres_per_unit.x(), metres_per_unit.y());
        double cell = unit_m > 0.0 ? gsd_metres / unit_m : gsd_metres;
        // Sanity floor only. The measured GSD is the ground truth the user asked
        // for; the DEM cell is just a reminder that a grid far finer than the
        // surface it resamples cannot add detail. A floor of a quarter cell
        // (the old rule) overrode the measurement: a 1 m DEM forced a 0.25 m
        // ortho even when the photographs resolved 0.4 m, quadrupling the run
        // for no visible gain. An eighth of the DEM cell only catches a
        // measurement that is wrong by an order of magnitude.
        if (raster_present) {
            cell = std::max(cell, 0.125 * std::max(raster_grid.pixel_size_x,
                                                   raster_grid.pixel_size_y));
        }
        return cell;
    };

    // What the photographs themselves resolve, in metres. Kept for the memory
    // message: a run that has to be coarsened should say what it was aiming for.
    const bool have_surface = streamed_surface || !surface.empty();
    double measured_gsd_metres = 0.0;
    double resolution = options.resolution;  // plane units; 0 = automatic
    if (!(resolution > 0.0)) {
        if (!have_surface && options.surface == "elevation") {
            throw ValueError("BuildOrthomosaic: the chunk has no elevation model");
        }
        if (have_surface) {
            const double plane_y = surface.grid.pixel_center(0, surface.grid.height / 2).y();
            const double gsd = streamed_surface ? measure_streamed_gsd_metres(plane_y)
                                                : measure_gsd_metres(surface, surface_nodata, plane_y);
            if (gsd > 0.0) {
                measured_gsd_metres = gsd;
                resolution = plane_resolution_for(gsd, surface.grid, true);
            } else {
                // No camera's principal axis reaches this DEM (a narrow
                // reconstruction strip, say). The DEM's own cell is the honest
                // fallback: it is in the right units and is no coarser than the
                // surface the ortho resamples.
                resolution = std::max(surface.grid.pixel_size_x, surface.grid.pixel_size_y);
            }
        }
        // A model-only run still has no surface here; its measured cell is
        // resolved below once the DSM exists.
    }

    if (options.surface != "elevation") {
        // A DSM from the mesh (or the dense cloud), in the same frame and at
        // the ortho resolution. The builder picks its own grid from the
        // source's extent, which is what the ortho should cover when the DEM
        // is missing or stale.
        const bool from_cloud = options.surface == "point_cloud";
        if (from_cloud && source_chunk.point_cloud().points.empty()) {
            throw ValueError("BuildOrthomosaic: surface_data=\"point_cloud\" needs a dense "
                             "cloud; run BuildPointCloud first");
        }
        if (!from_cloud && source_chunk.model().empty()) {
            throw ValueError("BuildOrthomosaic: surface_data=\"model\" needs a mesh; run "
                             "BuildModel first");
        }
        elevation::DemOptions dsm_options;
        dsm_options.source = from_cloud ? "point_cloud" : "model";
        dsm_options.interpolation = "enabled";
        // Without a DEM the mesh has to be rasterised before a footprint can be
        // measured on it; rasterise coarsely first, measure, then rebuild at the
        // measured cell. The DSM's own automatic cell (the median mesh edge) is
        // the natural provisional value.
        dsm_options.resolution = resolution;
        // The DSM must land on the same plane the frame chose: `surface_crs`,
        // which is the DEM's own CRS, or the requested one when a reprojection
        // above switched the plane (unset = the same auto rule).
        dsm_options.crs = surface_crs;
        dsm_options.tgv = false;  // a rasterised mesh needs no smoothing
        Elevation dsm =
            elevation::build_dem(*chunk, dsm_options, [&](double fraction) {
                progress.update("initialize", 0.5 + 0.2 * fraction);
            });
        if (!(resolution > 0.0)) {
            // Automatic cell on the mesh surface alone.
            const double gsd = measure_gsd_metres(dsm.raster, dsm.nodata,
                                                 dsm.raster.grid.pixel_center(
                                                     0, dsm.raster.grid.height / 2)
                                                     .y());
            if (gsd > 0.0) {
                const double cell =
                    plane_resolution_for(gsd, dsm.raster.grid, !dsm.raster.empty());
                if (std::abs(cell / dsm.raster.grid.pixel_size_x - 1.0) > 0.05) {
                    dsm_options.resolution = cell;
                    dsm = elevation::build_dem(*chunk, dsm_options, [&](double fraction) {
                        progress.update("initialize", 0.7 + 0.1 * fraction);
                    });
                }
                resolution = cell;
            }
        }
        // With no DEM, the ortho grid follows the DSM the mesh produced: its cell
        // is the measured one when the footprint could be resolved, or the
        // builder's own automatic value (median mesh edge) when it could not.
        if (!(resolution > 0.0)) {
            resolution = dsm.raster.grid.pixel_size_x;
        }
        surface = dsm.raster;
        surface_nodata = dsm.nodata;
        // dsm_options.crs above is exactly what the frame was built from (the
        // DEM's CRS, or the request / auto rule when there is no DEM), so the
        // DSM and the ortho share a plane by construction.
    }

    if (!(resolution > 0.0)) {
        // Nothing measurable and no surface cell to fall back on. This is only
        // reachable from a Local frame with an empty DEM, which the checks above
        // reject; guard against a non-positive grid rather than divide by zero.
        throw ValueError("BuildOrthomosaic: cannot derive an output resolution; pass "
                         "resolution explicitly");
    }

    // Opt-in: straighten building tops in the working DEM copy. The stored
    // elevation asset is untouched; `surface` is this run's own copy.
    if (options.roof_edge_interpolation && !surface.empty()) {
        ortho::RoofEdgeOptions roof_options;
        roof_options.gradient_threshold = options.roof_gradient_threshold;
        const Eigen::Vector2d unit = frame.metres_per_plane_unit(
            surface.grid.pixel_center(0, surface.grid.height / 2).y());
        roof_options.metres_per_unit_x = unit.x();
        roof_options.metres_per_unit_y = unit.y();
        const ortho::RoofEdgeReport roof_report =
            ortho::interpolate_dem_roof_edges(surface, surface_nodata, roof_options);
        if (Log::enabled(LogLevel::Info)) {
            log(LogLevel::Info) << "BuildOrthomosaic: roof-edge interpolation fitted "
                                << roof_report.components << " plane(s) and snapped "
                                << roof_report.snapped << " edge cell(s)";
        }
    }

    // Honor ALPHASHAPE_MEMORY_LIMIT_MB like the other tasks (and the platform
    // ALPHASHAPE_MEMORY_BUDGET_MB / physical memory when it is unset).
    const std::uint64_t budget = core::default_limit_bytes();
    const double photo_cells = largest_photograph_cells(cameras);
    HeightRange heights;
    if (streamed_surface) {
        const StreamedRange streamed = streamed_height_range(dem, /*finite_only=*/false);
        heights.lowest = streamed.lowest;
        heights.highest = streamed.highest;
    } else {
        heights = surface_height_range(surface, surface_nodata);
    }

    // -- decode scale --------------------------------------------------------
    // When the output cell is much coarser than the photographs' own ground
    // pixel, decoding every frame at full resolution is wasted work and wasted
    // cache: a 20 cm ortho over 2.4 cm photos needs no more than a 1/2 decode,
    // and the cache then holds 4x as many frames. The rule keeps a 4x margin --
    // a decoded pixel is at most a QUARTER of an output cell -- because a
    // decoded pixel about the size of the cell is blurred twice (the DCT
    // downscale, then the rectifier's bilinear read at an arbitrary phase) and
    // the ortho softens; the quality benchmark showed a measurable softening
    // even at a half-cell pixel, so the margin is a quarter cell.
    // The denominator is chosen ONCE for the run from the finest ground pixel
    // any camera resolves (see finest_ground_pixel_metres), so every frame is
    // decoded at the same scale and the geometry (which divides by it) is
    // uniform. A native-resolution output yields 1, leaving the default run
    // byte-identical.
    //
    // The height the estimate measures from is a high PERCENTILE of the valid
    // surface samples, not the single highest one: one spike (a crane, a DEM
    // noise outlier) would otherwise make the finest ground pixel tiny and
    // silently disable the scaled decode for the whole run. A non-finite
    // percentile (a surface with no valid sample) falls back to the highest
    // sample, and an invalid range to 0 ("no scaling").
    const double surface_high = streamed_surface
                                    ? streamed_height_percentile(dem, 0.99)
                                    : ortho::surface_height_percentile(surface, surface_nodata, 0.99);
    const double finest_ground_pixel = finest_ground_pixel_metres(
        cameras, plane_centres,
        std::isfinite(surface_high) ? surface_high : (heights.valid() ? heights.highest : 0.0));
    // The cell is in plane units; convert to metres for the comparison. A
    // Geographic plane carries degrees, so the ratio would be meaningless
    // without the frame's metres-per-unit.
    const auto cell_metres_for = [&frame](const RasterGrid& g) {
        const Eigen::Vector2d mpu =
            frame.metres_per_plane_unit(g.pixel_center(0, g.height / 2).y());
        return std::max(g.pixel_size_x * mpu.x(), g.pixel_size_y * mpu.y());
    };
    // The denominator is fixed from the FINAL grid, which the memory guard may
    // still coarsen; the guard's own estimate uses the same denominator so the
    // plan and the run agree. It is recomputed after the guard settles the grid.
    int decode_denom = 1;
    // The per-frame cost the plan charges: the full-resolution pixel count
    // divided by denom^2, i.e. what one decoded frame actually occupies.
    const auto scaled_photo_cells = [&photo_cells](int denom) {
        return photo_cells / (static_cast<double>(denom) * static_cast<double>(denom));
    };

    // -- the DEM's support mask ----------------------------------------------
    // The DEM still records its support mask (1 = measured or interpolated
    // inside the measured area, 0 = extrapolated beyond it); it is kept in the
    // project and its sidecar for reporting and future use. The ortho does NOT
    // clip to it: clipping to the measured hull removed correctly rendered flat
    // surface (water, a uniform field) on a coastal block, where the sea has
    // almost no dense points but the filled DEM is flat and rectifies cleanly.
    // The ortho therefore rectifies onto every valid DEM cell (measured or
    // filled within the DEM's own fill region), and a stretched view is rejected
    // by the incidence-vs-surface-normal test in orthorectify() instead. The
    // `support` argument is left null so no mask gates the output.
    const ortho::OrthoSupport* support = nullptr;

    // -- memory guard, BEFORE any cell-sized allocation ----------------------
    // Refuse (or, for the automatic cell, coarsen) a run whose peak cannot fit
    // before allocating anything: a bare std::bad_alloc half-way through
    // rectification -- after the node map, the tiles and several grid-sized
    // buffers exist -- leaves the OS thrashing and tells the user nothing. The
    // estimate is the per-stage anatomy above plus the summed footprint boxes.
    //
    // The plane->local node map is itself cells * 20 B, so the estimate has to be
    // produced WITHOUT building it: `predicted_footprint_cells` evaluates the
    // exact frame transform at the two points it needs (the grid's mid column at
    // the surface's lowest and highest height) and allocates nothing.
    const auto peak_at = [&](const RasterGrid& candidate_grid) {
        const double footprint_cells =
            predicted_footprint_cells(cameras, candidate_grid, heights, frame);
        const std::uint64_t cells = static_cast<std::uint64_t>(candidate_grid.width) *
                                    static_cast<std::uint64_t>(candidate_grid.height);
        // The candidate grid's own cell decides the decode scale, so the
        // estimate reflects the frames the run would actually hold.
        const int denom =
            ortho::choose_decode_denominator(cell_metres_for(candidate_grid), finest_ground_pixel);
        return estimate_peak_bytes(cells, footprint_cells, !frame.is_local(),
                                   scaled_photo_cells(denom), options.ghosting_filter,
                                   options.seam_min_region > 0);
    };
    const auto grid_at = [&surface](double cell) {
        return ortho_grid_for(surface.grid, cell);
    };

    // -- out-of-core output ----------------------------------------------------
    // Whether the assembled RGBA lives in an on-disk store, and the plan that
    // goes with it. "off" never does; "on" always does (and refuses the two
    // features that need the whole grid in memory); "auto" does only when the
    // whole-grid working set -- output RGBA, label field, every camera's
    // rectified buffer and the blend pyramid, exactly the single-piece
    // estimate -- exceeds a quarter of the budget, and silently stays in memory
    // for those two features.
    const bool texture_fill_run =
        options.fill_holes && options.hole_fill_method == HoleFillMethod::Texture;
    if (options.out_of_core == "on") {
        if (band_count > 0) {
            throw ValueError("BuildOrthomosaic: out_of_core=\"on\" does not support multiband "
                             "output (the spectral planes are held in memory); use "
                             "out_of_core=\"off\"");
        }
        if (texture_fill_run) {
            throw ValueError("BuildOrthomosaic: out_of_core=\"on\" does not support "
                             "hole_fill_method=\"texture\" (the exemplar fill needs the whole "
                             "grid); use \"smooth\" or out_of_core=\"off\"");
        }
    }
    const auto choose_store_output = [&](const OrthoBlockPlanInput& input) {
        if (options.out_of_core == "off") {
            return false;
        }
        if (options.out_of_core == "on") {
            return true;
        }
        if (band_count > 0 || texture_fill_run || input.budget_bytes == 0) {
            return false;
        }
        const double whole = estimate_peak_bytes(
            static_cast<std::uint64_t>(input.grid_width) *
                static_cast<std::uint64_t>(input.grid_height),
            input.footprint_cells, input.has_node_map, input.photo_cells,
            input.ghosting_filter, input.seam_merge);
        return core::exceeds_quarter_budget(whole, input.budget_bytes);
    };
    // Plan with the output placement decided. A store-backed run is always
    // blocked (the single-piece path assembles one dense grid), so when the
    // budget alone would not split the grid, `band_rows` does.
    const auto plan_with_output_once = [&](OrthoBlockPlanInput input, bool& store_output) {
        store_output = choose_store_output(input);
        input.store_backed_output = store_output;
        if (store_output && input.budget_bytes != 0) {
            // The model's measured error on the 8200x8200 build is +/-5% between
            // identical runs (growth 505 and 520 MB against one prediction), so a
            // plan whose prediction sits exactly at the budget lands over it half
            // the time. A store-backed run plans against 90% of its budget.
            input.budget_bytes = static_cast<std::uint64_t>(
                static_cast<double>(input.budget_bytes) * kStoreModelMargin);
        }
        OrthoBlockPlan planned = plan_ortho_blocks(input);
        if (store_output && planned.block_cells == 0) {
            // The whole-grid estimate fit, so plan_ortho_blocks returned the
            // single-piece layout. A store-backed run must stay blocked (the
            // single-piece path assembles a dense label grid). An explicit
            // band_rows side is used as before; the default 0 picks the largest
            // power-of-two side that fits, which is one block over the grid when
            // that fits, instead of the old unconditional 256-cell default that
            // turned every fitting out-of-core run into many tiny blocks.
            bool picked = false;
            if (options.band_rows > 0) {
                input.forced_block_cells = options.band_rows;
                planned = plan_ortho_blocks(input);
                picked = true;
            } else {
                for (int side = kMaxBlockCells; side >= kMinStoreBlockCells; side /= 2) {
                    OrthoBlockPlanInput candidate_input = input;
                    candidate_input.forced_block_cells = side;
                    OrthoBlockPlan candidate = plan_ortho_blocks(candidate_input);
                    if (candidate.estimated_peak_bytes <=
                        static_cast<double>(candidate_input.budget_bytes)) {
                        planned = candidate;
                        picked = true;
                        break;
                    }
                }
            }
            if (!picked) {
                input.forced_block_cells = kMinStoreBlockCells;
                planned = plan_ortho_blocks(input);
                // The smallest store block did not fit the planner's budget
                // either: flag it as over budget so the resolution guard below
                // coarsens (or refuses) instead of running over the limit.
                if (planned.estimated_peak_bytes >
                    static_cast<double>(input.budget_bytes)) {
                    planned.coarsened = true;
                }
            }
        }
        return planned;
    };
    // The block layout changes the mosaic's pixels a little (a blocked pyramid
    // blend is not identical to a differently blocked one), so the plan must not
    // move for a run that fitted before. Plan with the colour pass charged at the
    // worst case first, exactly as before; only a run that plan would coarsen or
    // refuse is planned again with the colour pass charged at the overlap depth
    // its sampler can reach (see colour_pass_overlap_depth).
    bool colour_depth_bounded_used = false;
    bool label_first_charge_used = false;
    const auto plan_with_output = [&](OrthoBlockPlanInput input, bool& store_output) {
        input.bounded_colour_depth = false;
        OrthoBlockPlan planned = plan_with_output_once(input, store_output);
        if (planned.coarsened && input.colour_correction && !input.camera_boxes.empty()) {
            input.bounded_colour_depth = true;
            bool bounded_store = false;
            OrthoBlockPlan bounded = plan_with_output_once(input, bounded_store);
            if (!bounded.coarsened) {
                store_output = bounded_store;
                planned = bounded;
                colour_depth_bounded_used = true;
            }
        }
        // Last resort before the caller coarsens the cell: charge the tiles the
        // label-first path really holds instead of every camera's full footprint.
        if (planned.coarsened && options.label_first && !options.ghosting_filter) {
            input.label_first_tiles = true;
            input.bounded_colour_depth =
                input.colour_correction && !input.camera_boxes.empty();
            bool lf_store = false;
            OrthoBlockPlan lf = plan_with_output_once(input, lf_store);
            if (!lf.coarsened) {
                store_output = lf_store;
                planned = lf;
                colour_depth_bounded_used = input.bounded_colour_depth;
                label_first_charge_used = true;
            }
        }
        return planned;
    };

    // -- block plan for a candidate grid -------------------------------------
    // The block layout is what actually bounds memory now, so the guard asks
    // the planner rather than comparing the whole-grid peak with the budget:
    // a grid that does not fit in one piece is fine as long as a minimum block
    // of it does. Only a grid where even that fails falls back to coarsening.
    // The surface the run keeps resident, for the plan. A whole in-memory surface
    // is its heights plus the max-height pyramid built from it (a third more
    // again); a store-backed DEM that is not streamed also holds the cached copy
    // the materialisation leaves behind. A streamed surface holds none of it
    // through the blocks, only a temporary pair while the colour model runs.
    const double surface_cells = static_cast<double>(std::max(0, surface.grid.width)) *
                                 static_cast<double>(std::max(0, surface.grid.height));
    const double whole_surface_bytes =
        surface_cells * static_cast<double>(sizeof(float)) * (1.0 + 4.0 / 3.0);
    const double surface_resident_bytes =
        streamed_surface ? 0.0
                         : whole_surface_bytes +
                               (dem.store_backed() ? surface_cells * sizeof(float) : 0.0);
    const double colour_surface_bytes =
        streamed_surface && options.colour != ColourMode::None ? whole_surface_bytes : 0.0;
    const auto plan_at = [&](const RasterGrid& candidate_grid) {
        OrthoBlockPlanInput input;
        input.grid_width = candidate_grid.width;
        input.grid_height = candidate_grid.height;
        input.footprint_cells = predicted_footprint_cells(cameras, candidate_grid, heights, frame);
        input.camera_boxes = predicted_footprint_boxes(cameras, candidate_grid, heights, frame);
        const int denom =
            ortho::choose_decode_denominator(cell_metres_for(candidate_grid), finest_ground_pixel);
        input.photo_cells = scaled_photo_cells(denom);
        input.camera_count = static_cast<int>(cameras.size());
        input.has_node_map = !frame.is_local();
        input.fill_holes = options.fill_holes;
        input.texture_fill =
            options.fill_holes && options.hole_fill_method == HoleFillMethod::Texture;
        input.colour_correction = options.colour != ColourMode::None;
        input.surface_resident_bytes = surface_resident_bytes;
        input.colour_surface_bytes = colour_surface_bytes;
        input.ghosting_filter = options.ghosting_filter;
        input.seam_merge = options.seam_min_region > 0;
        input.budget_bytes = budget;
        input.forced_block_cells = 0;
        bool store_output = false;
        return plan_with_output(input, store_output);
    };

    RasterGrid grid = ortho_grid_for(surface.grid, resolution);
    const OrthoBlockPlan default_plan = plan_at(grid);
    // For the human-readable diagnostics: what the whole grid in one piece
    // would have needed. The planner's own figure is the blocked peak.
    const double default_peak = peak_at(grid);
    if (budget != 0 && default_plan.coarsened) {
        if (options.resolution > 0.0) {
            throw ValueError(
                "BuildOrthomosaic needs about " + platform::format_gb(default_peak) +
                " at resolution " + format_number(resolution) +
                " m even in " + std::to_string(kMinBlockCells) + "-cell blocks; this machine has " +
                platform::format_gb(static_cast<double>(
                    platform::total_physical_memory_bytes())) +
                " and " + core::describe_memory_limit() +
                ". Set a coarser resolution (e.g. " +
                format_number(round_sig3(resolution * 4.0)) + " m).");
        }

        // Automatic cell: coarsen to the finest value that fits rather than
        // refusing a run the user did not ask to be at a particular scale.
        //
        // The planner's verdict is monotone non-increasing in the cell size (a
        // coarser cell means fewer output cells, and every grid-proportional and
        // footprint-proportional term shrinks with it), so the finest fitting
        // cell can be found by bisection:
        //
        //   1. bracket it -- double the cell until a minimum block fits (coarsening
        //      always ends at a 1x1 grid, whose estimate is tiny, so this
        //      terminates unless even one cell's photograph does not fit);
        //   2. bisect geometrically between the last too-fine and the last
        //      fitting cell;
        //   3. round the answer UP to three significant figures (rounding to
        //      nearest could land back on the far side of the budget) and
        //      re-check; nudge up 1% if the rounding lost the fit.
        const double default_resolution = resolution;
        double too_fine = resolution;  // known: does not fit
        double fits = 0.0;             // known: fits
        for (int step = 0; step < 48; ++step) {
            const double trial = too_fine * 2.0;
            if (!std::isfinite(trial)) {
                break;
            }
            if (!plan_at(grid_at(trial)).coarsened) {
                fits = trial;
                break;
            }
            too_fine = trial;
        }
        if (!(fits > 0.0)) {
            throw ValueError(
                "BuildOrthomosaic cannot fit even the smallest ortho in this machine's " +
                core::describe_memory_limit() +
                " (the decoded photographs alone need more). Close other applications "
                "first, or free memory and retry.");
        }
        for (int step = 0; step < 60; ++step) {
            const double mid = std::sqrt(too_fine * fits);  // geometric midpoint
            if (!(mid > too_fine) || !(mid < fits)) {
                break;
            }
            if (!plan_at(grid_at(mid)).coarsened) {
                fits = mid;
            } else {
                too_fine = mid;
            }
        }
        // Round up, then make sure the rounding did not put it back over the
        // budget. Each nudge is at least 1% coarser, so this always terminates
        // long before the cap; the cap is only a guard.
        double chosen = ceil_sig3(fits);
        bool fits_after_rounding = false;
        for (int step = 0; step < 64; ++step) {
            if (!plan_at(grid_at(chosen)).coarsened) {
                fits_after_rounding = true;
                break;
            }
            chosen = ceil_sig3(chosen * 1.01);
        }
        if (!fits_after_rounding) {
            throw ValueError(
                "BuildOrthomosaic could not settle on a resolution that fits this " +
                core::describe_memory_limit() +
                ". Set a resolution explicitly, or close other applications and retry.");
        }
        grid = grid_at(chosen);
        resolution = chosen;

        log(LogLevel::Warn)
            << "BuildOrthomosaic: ground sample distance is "
            << format_number(measured_gsd_metres > 0.0 ? measured_gsd_metres
                                                       : default_resolution)
            << " m but a " << format_number(default_resolution)
            << " m ortho needs ~" << platform::format_gb(default_peak) << " ("
            << core::describe_memory_limit() << "); building at "
            << format_number(resolution)
            << " m instead. Set resolution explicitly to override (needs more memory) "
               "or free memory.";
        // The reason and the numbers: which part of the smallest plan did not fit
        // the budget at the requested cell, so a coarsened run can be diagnosed
        // (and the term that is too large can be fixed) from the log alone.
        const double window_part = default_plan.estimated_window_bytes;
        const double fill_part = default_plan.estimated_fill_bytes;
        const double colour_part =
            default_plan.estimated_colour_bytes + default_plan.estimated_surface_bytes;
        const char* binding = "the block working set";
        double largest = window_part;
        if (fill_part > largest) {
            binding = "the assembled-grid hole fill";
            largest = fill_part;
        }
        if (colour_part > largest) {
            binding = "the colour-correction pass";
        }
        log(LogLevel::Warn)
            << "BuildOrthomosaic: the " << format_number(default_resolution)
            << " m plan does not fit even in its smallest blocks (" << default_plan.block_cells
            << " cells): predicted peak " << platform::format_gb(default_plan.estimated_peak_bytes)
            << " against a budget of " << platform::format_gb(static_cast<double>(budget))
            << "; largest part: " << binding << " (block working set "
            << platform::format_gb(window_part) << ", hole fill "
            << platform::format_gb(fill_part) << ", colour pass + surface "
            << platform::format_gb(colour_part) << ", resident surface "
            << platform::format_gb(default_plan.estimated_surface_bytes) << ", photo cache "
            << platform::format_gb(static_cast<double>(default_plan.photo_cache_bytes))
            << "); the whole grid in one piece would need " << platform::format_gb(default_peak)
            << ".";
    }
    progress.update("initialize", 1.0);

    // -- block layout --------------------------------------------------------
    // A run whose whole grid fits keeps the previous single-piece behaviour. A
    // larger one is processed block by block: each block rectifies only the
    // cameras whose footprint reaches it, into block+margin buffers, and only
    // the block's interior is copied into the assembled output.
    //
    // The layout is re-planned on the FINAL grid (the guard above may have
    // coarsened it) so the estimate and the margin match what actually runs.
    // The decode scale is fixed here, from the final cell, and every frame the
    // run decodes uses it.
    decode_denom = ortho::choose_decode_denominator(cell_metres_for(grid), finest_ground_pixel);
    OrthoBlockPlanInput plan_input;
    plan_input.grid_width = grid.width;
    plan_input.grid_height = grid.height;
    plan_input.footprint_cells = predicted_footprint_cells(cameras, grid, heights, frame);
    plan_input.camera_boxes = predicted_footprint_boxes(cameras, grid, heights, frame);
    plan_input.photo_cells = scaled_photo_cells(decode_denom);
    plan_input.camera_count = static_cast<int>(cameras.size());
    plan_input.has_node_map = !frame.is_local();
    plan_input.fill_holes = options.fill_holes;
    plan_input.texture_fill =
        options.fill_holes && options.hole_fill_method == HoleFillMethod::Texture;
    plan_input.colour_correction = options.colour != ColourMode::None;
    plan_input.surface_resident_bytes = surface_resident_bytes;
    plan_input.colour_surface_bytes = colour_surface_bytes;
    plan_input.ghosting_filter = options.ghosting_filter;
    plan_input.seam_merge = options.seam_min_region > 0;
    plan_input.budget_bytes = budget;
    plan_input.forced_block_cells =
        static_cast<int>(std::max<std::int64_t>(0, params.get_int("block_size")));
    // A test hook: force the disk spill on or off regardless of the plan, so a
    // test can compare the two paths on the same run. Unset (the normal case)
    // leaves the decision to the plan and the free-space check.
    const std::string spill_override = platform::get_env("ALPHASHAPE_ORTHO_SPILL");
    const bool spill_forced_off = spill_override == "0";
    const bool spill_forced_on = spill_override == "1";
    bool use_store = false;
    colour_depth_bounded_used = false;
    label_first_charge_used = false;
    OrthoBlockPlan plan = plan_with_output(plan_input, use_store);
    if (label_first_charge_used && Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info)
            << "BuildOrthomosaic: rectified tiles are charged at what the label-first path "
               "holds (the full-footprint charge left no fitting layout)";
    }
    if (colour_depth_bounded_used && Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info)
            << "BuildOrthomosaic: the colour pass is charged at the overlap depth of the "
               "photograph footprints (the worst-case charge left no fitting layout)";
    }
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "BuildOrthomosaic: "
                            << (use_store ? "out-of-core output: the assembled orthomosaic is "
                                            "written to an on-disk store"
                                          : "in-memory output")
                            << " (out_of_core=" << options.out_of_core << ")";
    }

    // The plane->local fallback height is a whole-DEM median: scanned once here
    // and handed to each block's map, instead of once per block.
    const double fallback_height =
        frame.is_local() ? 0.0
                         : (streamed_surface ? streamed_median_height(dem)
                                             : median_height(surface, surface_nodata));

    // The DEM's own valid height range, measured once and handed to every
    // rectification: without it orthorectify() rescans the whole DEM for the
    // footprint clip and the occlusion ceiling once per (block, camera).
    ortho::OrthoSurfaceRange surface_range;
    surface_range.lowest = heights.valid() ? heights.lowest : 0.0;
    surface_range.highest = heights.valid() ? heights.highest : 0.0;

    // The DEM's max-height pyramid, built once and handed to every
    // rectification and surface-point projection: the occlusion march skips over
    // terrain the climbing ray is already above instead of sampling every step.
    // The output is byte-identical to the null-pointer march.
    // The mesh that also occludes (visibility = "mesh"); null keeps the DEM-only
    // visibility, which is the default and leaves every output byte unchanged.
    const Mesh* const mesh_for_visibility =
        options.mesh_visibility ? &source_chunk.model() : nullptr;
    // A streamed surface builds the pyramid of each block's own DEM window in the
    // block loop instead; the whole-surface one would be a DEM-sized copy.
    const ortho::OcclusionMaxPyramid occlusion_pyramid =
        streamed_surface ? ortho::OcclusionMaxPyramid{}
                         : ortho::build_occlusion_max_pyramid(surface, surface_nodata);
    std::optional<StreamedSurfaceWindows> surface_windows;
    if (streamed_surface) {
        surface_windows.emplace(dem);
    }
    // The cells beyond a block's own window that its rectification reads: the
    // bilinear sample's neighbours, the surface normal's neighbours, the
    // pyramid's 2x2 nodes and the march step's rounding.
    constexpr int kSurfaceWindowPadCells = 4;

    // The ortho grid and the DEM share a plane: in a Geographic frame both are
    // in degrees, so heights divide by degrees. The orthorectifier's occlusion
    // march compares a ray against metre heights and needs the ground metric,
    // which is why it is handed the frame's metres-per-unit explicitly.
    const double occlusion_tolerance =
        kOcclusionToleranceCells * surface.grid.pixel_size_x *
        std::max(frame.metres_per_plane_unit(grid.pixel_center(0, grid.height / 2).y()).x(),
                 frame.metres_per_plane_unit(grid.pixel_center(0, grid.height / 2).y()).y());

    // The assembled product, written block by block. RGBA + labels is the only
    // grid-sized object the blocked path ever holds, and it is allocated at the
    // FIRST block's copy: the single-piece path then has exactly the previous
    // allocation order (mosaic alive, then the result), so its peak and bytes
    // are unchanged.
    Orthomosaic result;
    result.raster.grid = grid;
    result.raster.channels = 4;
    const std::size_t output_cells =
        static_cast<std::size_t>(grid.width) * static_cast<std::size_t>(grid.height);
    // The out-of-core output: each block's interior is written to a tiled store
    // under a scratch tree the finished orthomosaic owns.
    std::shared_ptr<ScratchDir> output_scratch;
    std::shared_ptr<TiledRasterStore<std::uint8_t>> output_store;
    // A resumable run keeps the store in a folder of its own, with a progress file and
    // the seam labels; its store is created over the tiles an interrupted run left.
    std::optional<Checkpoint> checkpoint;
    fs::path labels_snapshot_file;
    const bool resumable = use_store && options.resume;
    if (options.resume && !use_store) {
        log(LogLevel::Info) << "BuildOrthomosaic: resume applies to the out-of-core path; this "
                               "run builds in memory and starts from the beginning";
    }
    if (use_store) {
        int store_tile_override = 0;
        if (resumable) {
            output_scratch = std::make_shared<ScratchDir>(
                open_resume_scratch(document.path(), "BuildOrthomosaic", options.params_hash,
                                    chunk->id()));
            std::vector<std::string> shape_layers;
            if (!options.seamlines_layer.empty()) {
                shape_layers.push_back(options.seamlines_layer);
            }
            checkpoint.emplace(output_scratch->path(), "BuildOrthomosaic", options.params_hash,
                               chunk_input_hash(*chunk, shape_layers));
            labels_snapshot_file = output_scratch->path() / "labels.bin";
            // A run that died while a block was being written, or inside the final hole
            // fill, left tiles that cannot be trusted: nothing short of a clean start works.
            if (checkpoint->resumed() &&
                (checkpoint->done(checkpoint->unit_key("block_open")) ||
                 checkpoint->done(checkpoint->unit_key("tail_open")))) {
                log(LogLevel::Warn) << "BuildOrthomosaic: the interrupted run died while writing; "
                                       "starting from the first block";
                checkpoint->reset();
            }
            // The store already holds tiles from the interrupted run, so a resume
            // must stay on the block side and store tile size they were written
            // with: the memory limit (and so the freshly planned block side) can
            // differ from the cancelled run's. Reuse the recorded layout when it
            // matches what this run can build; reject an incompatible or missing
            // record and start clean instead of mixing two layouts in one store.
            int resumed_tile_size = 0;
            if (checkpoint->resumed()) {
                int recorded_side = 0;
                int recorded_tile = 0;
                if (!decode_store_layout(checkpoint->output(checkpoint->unit_key("plan")),
                                         recorded_side, recorded_tile)) {
                    log(LogLevel::Warn)
                        << "BuildOrthomosaic: the checkpoint has no usable block layout; "
                           "starting from the first block";
                    checkpoint->reset();
                } else {
                    if (recorded_side != plan.block_cells) {
                        OrthoBlockPlanInput resumed_input = plan_input;
                        resumed_input.forced_block_cells = recorded_side;
                        bool resumed_store = false;
                        const OrthoBlockPlan resumed_plan =
                            plan_with_output(resumed_input, resumed_store);
                        if (!resumed_store || resumed_plan.block_cells != recorded_side) {
                            log(LogLevel::Warn)
                                << "BuildOrthomosaic: the checkpoint's block layout no longer "
                                   "applies; starting from the first block";
                            checkpoint->reset();
                        } else {
                            plan = resumed_plan;
                            log(LogLevel::Info)
                                << "BuildOrthomosaic: resuming with the recorded "
                                << recorded_side << "-cell blocks";
                        }
                    }
                    if (checkpoint->resumed()) {
                        resumed_tile_size = recorded_tile;
                    }
                }
            }
            if (resumed_tile_size > 0) {
                store_tile_override = resumed_tile_size;
            }
        } else {
            output_scratch = std::make_shared<ScratchDir>(document.path(), "ortho-out-of-core");
        }
        TiledRasterOptions<std::uint8_t> store_options;
        // Match the store tile to the block side so each block writes whole tiles
        // aligned to its own origin. A fixed 512-cell tile under a smaller block
        // (the store plan's 256-cell minimum, or a forced 192-cell band) turned
        // every block write into a read-modify-write of the same tile: up to one
        // full encode, write and decode per quadrant. The largest multiple-of-16
        // divisor of the side up to 512 keeps blocks and tiles aligned.
        store_options.tile_size = store_tile_override > 0
                                      ? store_tile_override
                                      : store_tile_size_for_block(plan.block_cells);
        store_options.channels = 4;
        store_options.grid = grid;
        store_options.root = output_scratch->file("ortho");
        store_options.compression = 1;
        store_options.memory_cache_bytes = 16ULL * 1024ULL * 1024ULL;
        store_options.source = "BuildOrthomosaic out-of-core";
        output_store = std::make_shared<TiledRasterStore<std::uint8_t>>(
            TiledRasterStore<std::uint8_t>::create(store_options));
        if (checkpoint) {
            // Record the layout before any block writes, so a later resume (even
            // under a different memory limit) continues on the same blocks and
            // store tiles.
            checkpoint->mark(checkpoint->unit_key("plan"),
                             encode_store_layout(plan.block_cells, store_options.tile_size));
            checkpoint->flush();
        }
    }
    if (plan.block_cells > 0) {
        log(LogLevel::Info) << "BuildOrthomosaic: processing in " << plan.columns << "x"
                            << plan.rows << " blocks of " << plan.block_cells << " (+"
                            << plan.margin_cells << " margin, mosaic levels " << plan.levels
                            << "), predicted peak ~"
                            << platform::format_gb(plan.estimated_peak_bytes)
                            << " (predicted_peak_bytes="
                            << static_cast<std::uint64_t>(plan.estimated_peak_bytes) << "); "
                            << core::describe_memory_limit();
    }

    // Opt-in multiband: the assembled 16-bit band planes, one per band, on the
    // same grid as the display raster. Allocated lazily by the first block that
    // writes, exactly like the display raster, so an ordinary run never touches
    // them.
    if (band_count > 0) {
        result.bands.resize(static_cast<std::size_t>(band_count));
        for (GeoRaster<std::uint16_t>& plane : result.bands) {
            plane.grid = grid;
            plane.channels = 1;
        }
    }
    const auto ensure_band_storage = [&]() {
        if (band_count <= 0) {
            return;
        }
        for (GeoRaster<std::uint16_t>& plane : result.bands) {
            if (plane.data.empty()) {
                plane.data.assign(output_cells, 0);
            }
        }
    };

    std::unordered_map<std::int32_t, std::size_t> camera_slot;
    camera_slot.reserve(cameras.size());
    for (std::size_t i = 0; i < cameras.size(); ++i) {
        camera_slot.emplace(cameras[i].camera_id, i);
    }

    PhotoCache photos(plan.photo_cache_bytes, decode_denom);
    if (decode_denom > 1 && Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "BuildOrthomosaic: decoding photographs at 1/" << decode_denom
                            << " scale (output cell " << format_number(cell_metres_for(grid))
                            << " m, finest photo ground pixel "
                            << format_number(finest_ground_pixel) << " m)";
    }

    // -- opt-in multiband: the band source cache -----------------------------
    // The band planes are decoded at full resolution (a multiband TIFF is not a
    // JPEG, so the scaled decode does not apply) and cached by camera slot. The
    // cache is bounded by the same photo-cache budget; a miss re-reads the file.
    // Only allocated when `multiband` is set, so an ordinary run pays nothing.
    struct BandCache {
        std::uint64_t budget = 0;
        std::uint64_t used = 0;
        std::uint64_t clock = 0;
        struct Entry {
            std::size_t slot = 0;
            std::uint64_t bytes = 0;
            std::uint64_t last = 0;
            BandImage image;
        };
        std::vector<Entry> entries;
        std::unordered_map<std::size_t, std::size_t> index;

        const BandImage& get(std::size_t slot, const CameraEntry& entry) {
            const auto found = index.find(slot);
            if (found != index.end()) {
                entries[found->second].last = ++clock;
                return entries[found->second].image;
            }
            BandImage image = read_band_image(entry.image_path);
            std::uint64_t bytes = 0;
            for (const GeoRaster<float>& plane : image.planes) {
                bytes += static_cast<std::uint64_t>(plane.data.size()) * sizeof(float);
            }
            while (budget > 0 && !entries.empty() && used + bytes > budget) {
                std::size_t victim = 0;
                for (std::size_t i = 1; i < entries.size(); ++i) {
                    if (entries[i].last < entries[victim].last) {
                        victim = i;
                    }
                }
                used -= entries[victim].bytes;
                index.erase(entries[victim].slot);
                entries.erase(entries.begin() + static_cast<std::ptrdiff_t>(victim));
                for (std::size_t i = victim; i < entries.size(); ++i) {
                    index[entries[i].slot] = i;
                }
            }
            entries.push_back(Entry{slot, bytes, ++clock, std::move(image)});
            index.emplace(slot, entries.size() - 1);
            used += bytes;
            return entries.back().image;
        }
    };
    std::unique_ptr<BandCache> band_cache;
    if (band_count > 0) {
        band_cache = std::make_unique<BandCache>();
        band_cache->budget = plan.photo_cache_bytes;
    }

    // -- the disk spill ------------------------------------------------------
    // On a large flight the decoded-frame LRU cannot hold the cameras a block
    // needs, so almost every (block, camera) pair re-decodes the JPEG. The spill
    // decodes each photograph ONCE, writes it to a scratch file as tiles, and
    // lets every block read back only the crop it needs. It needs temporary disk
    // space of about the decoded size of the flight plus 2 GiB of headroom; when
    // that is not free (or the run is a single block, where the LRU already
    // holds the one frame) it is disabled and the run keeps the old behaviour
    // exactly. The tile LRU reuses the plan's photo-cache budget, so the spill
    // never asks for more RAM than the plan already reserved.
    std::unique_ptr<ortho::PhotoTileStore> spill;
    if (plan.block_cells > 0 && !spill_forced_off) {
        const double decoded_frame_bytes =
            3.0 * scaled_photo_cells(decode_denom) * static_cast<double>(cameras.size());
        const std::uint64_t required =
            static_cast<std::uint64_t>(std::ceil(decoded_frame_bytes)) +
            2048ULL * 1024ULL * 1024ULL;
        std::string reason;
        // The free-space check is skipped when a test forces the spill on, so the
        // test does not depend on the machine's free disk.
        spill = ortho::PhotoTileStore::create(plan.photo_cache_bytes, required,
                                              !spill_forced_on, reason);
        if (spill != nullptr) {
            if (Log::enabled(LogLevel::Info)) {
                log(LogLevel::Info) << "BuildOrthomosaic: spilling decoded photographs to "
                                    << spill->directory() << " (tiles of "
                                    << ortho::PhotoTileStore::kTileSize << " px, tile cache "
                                    << platform::format_gb(
                                           static_cast<double>(plan.photo_cache_bytes))
                                    << ")";
            }
        } else if (Log::enabled(LogLevel::Info)) {
            log(LogLevel::Info) << "BuildOrthomosaic: disk spill disabled (" << reason
                                << "); decoding photographs through the LRU cache";
        }
    }
    PhotoSource photos_source(photos, spill.get());

    // -- per-camera colour correction -----------------------------------------
    // Solved ONCE over the whole flight, before any block runs, so every block
    // applies the same model to the same camera. The model lives outside the
    // block loop for exactly that reason: a per-block solve would make
    // neighbouring blocks disagree at their shared border.
    //
    // The two modes share this one place because they are two members of one
    // family (a gain is the affine model with b = 0), must not be combined, and
    // must both be active BEFORE the seam labeller sees the tiles -- a seam cost
    // computed on uncorrected colour would pick the seam that looks cheapest
    // before the correction and then step after it.
    //
    // The estimators share the block loop's PhotoCache, so the flight is decoded
    // at most twice even when the cache is too small to keep it.
    std::vector<std::array<double, 3>> gains(
        cameras.size(), std::array<double, 3>{1.0, 1.0, 1.0});
    std::vector<ortho::CameraColour> colours(cameras.size());
    OrthoTiming timing;
    const auto colour_started = std::chrono::steady_clock::now();
    // The colour model reads the DEM at random, so a streamed run hands it a
    // temporary whole copy of the heights and its pyramid, freed (and returned to
    // the system, they are far above the allocator's threshold) before the first
    // block. The copy is read from the store directly, not through full_raster(),
    // whose cache would keep it alive for the lifetime of the document.
    GeoRaster<float> colour_surface_storage;
    ortho::OcclusionMaxPyramid colour_pyramid_storage;
    const GeoRaster<float>* colour_surface = &surface;
    const ortho::OcclusionMaxPyramid* colour_pyramid = &occlusion_pyramid;
    if (streamed_surface && options.colour != ColourMode::None) {
        colour_surface_storage = dem.materialise();
        colour_pyramid_storage =
            ortho::build_occlusion_max_pyramid(colour_surface_storage, surface_nodata);
        colour_surface = &colour_surface_storage;
        colour_pyramid = &colour_pyramid_storage;
    }
    if (options.colour == ColourMode::Gain) {
        gains = estimate_camera_gains(cameras, frame, *colour_surface, surface_nodata,
                                      surface_range, occlusion_tolerance, grid,
                                      kGainSampleStride, fallback_height, photos_source, progress,
                                      "color_correction", colour_pyramid);
        if (Log::enabled(LogLevel::Info)) {
            double lo = 1.0;
            double hi = 1.0;
            for (const auto& gain : gains) {
                for (const double g : gain) {
                    lo = std::min(lo, g);
                    hi = std::max(hi, g);
                }
            }
            log(LogLevel::Info) << "BuildOrthomosaic: gain compensation " << lo << " .. " << hi
                                << " over " << cameras.size() << " cameras (sample stride "
                                << kGainSampleStride << ")";
        }
    } else if (options.colour == ColourMode::Affine) {
        colours = estimate_camera_colours(cameras, frame, *colour_surface, surface_nodata,
                                          surface_range, occlusion_tolerance, grid,
                                          kGainSampleStride, photos_source, progress,
                                          "color_correction", colour_pyramid);
    }
    colour_surface = nullptr;
    colour_pyramid = nullptr;
    colour_surface_storage = GeoRaster<float>{};
    colour_pyramid_storage = ortho::OcclusionMaxPyramid{};
    timing.colour = seconds_between(colour_started, std::chrono::steady_clock::now());

    // The global cell lattice: a window's cell (col, row) is global cell
    // (col + wx0, row + wy0), and its centre is evaluated on the GLOBAL origin so
    // a block reproduces the whole grid's samples bit for bit.
    ortho::OrthoCellLattice cell_lattice;
    cell_lattice.origin_x = grid.origin_x;
    cell_lattice.origin_y = grid.origin_y;

    // The whole-grid node lattice and anchor, computed once so every block's
    // plane->local map reproduces the whole-grid map bit for bit inside its
    // window. Without this a block would recompute node coordinates from its own
    // origin, which differs from the global lattice in the last bit.
    PlaneToLocalLattice lattice;
    std::optional<PlaneToLocalLattice> block_lattice;
    if (!frame.is_local() && plan.block_cells > 0) {
        lattice.origin_x = grid.origin_x;
        lattice.origin_y = grid.origin_y;
        if (streamed_surface) {
            // The anchor samples the surface at the grid's first node only.
            PlaneBox anchor_box;
            anchor_box.min_x = anchor_box.max_x = grid.origin_x;
            anchor_box.min_y = anchor_box.max_y = grid.origin_y;
            lattice.anchor = plane_to_local_anchor(frame, grid,
                                                   surface_windows->read(anchor_box, 3),
                                                   surface_nodata, fallback_height);
        } else {
            lattice.anchor = plane_to_local_anchor(frame, grid, surface, surface_nodata,
                                                  fallback_height);
        }
        block_lattice = lattice;
    }

    // The heights a plane->local node map over `node_window` samples. An
    // in-memory surface is the run's own raster; a streamed one is read for the
    // window (and only when the frame needs a node map at all). The reference is
    // valid until the next call.
    const auto map_surface_for = [&](const RasterGrid& node_window) -> const GeoRaster<float>& {
        if (!streamed_surface || frame.is_local()) {
            return surface;
        }
        return surface_windows->read(plane_box_of(node_window), kSurfaceWindowPadCells);
    };

    const int columns = std::max(1, plan.columns);
    const int rows = std::max(1, plan.rows);
    const int total_blocks = columns * rows;
    int block_index = 0;
    // The single-piece path (plan.block_cells == 0) runs one block over the
    // whole grid; its labels are assembled densely and converted to runs at the
    // end, so the per-block write_row path is skipped for it.
    const bool single_piece = plan.block_cells == 0;
    // The single-piece path's dense label vector, filled by the one block and
    // converted to runs after the loop.
    std::vector<std::int32_t> dense_labels;
    // The out-of-crop counter is process-wide (the rectifier is shared), so zero
    // it here: the summary line then reports THIS run's crop misses, not the
    // history of every run in the process.
    ortho::reset_out_of_crop_read_count();

    // The block's window grid, built from its own cell range. Used for the block
    // being processed and (cheaply) for the next one, so the photograph cache
    // knows which decoded frames the following block will still need.
    struct BlockWindow {
        RasterGrid grid;
        int x0 = 0;  ///< first window column, in output-grid columns
        int y0 = 0;
    };
    const auto window_grid_for = [&grid](int bx0, int by0, int bx1, int by1, int margin) {
        BlockWindow block;
        block.x0 = std::max(0, bx0 - margin);
        block.y0 = std::max(0, by0 - margin);
        const int wx1 = std::min(grid.width, bx1 + margin);
        const int wy1 = std::min(grid.height, by1 + margin);
        RasterGrid& window = block.grid;
        window.pixel_size_x = grid.pixel_size_x;
        window.pixel_size_y = grid.pixel_size_y;
        window.origin_x = grid.origin_x + static_cast<double>(block.x0) * grid.pixel_size_x;
        window.origin_y = grid.origin_y - static_cast<double>(block.y0) * grid.pixel_size_y;
        window.width = wx1 - block.x0;
        window.height = wy1 - block.y0;
        return block;
    };

    // Cameras whose footprint reaches `window`. Skipping the others is what
    // makes a block cheap: their tiles would be empty anyway.
    const auto cameras_reaching =
        [&cameras, &heights, &frame](const RasterGrid& window,
                                     const std::function<Eigen::Vector3d(const Eigen::Vector3d&)>&
                                         to_local,
                                     const Eigen::Vector2d& metres_per_unit) {
            std::vector<std::size_t> reaching;
            reaching.reserve(cameras.size());
            for (std::size_t i = 0; i < cameras.size(); ++i) {
                const CameraEntry& entry = cameras[i];
                ortho::OrthoCamera probe;
                probe.calibration = entry.calibration;
                probe.R = entry.R;
                probe.t = entry.t;
                probe.plane_metres_per_unit = metres_per_unit;
                double local_low = heights.lowest;
                double local_high = heights.highest;
                if (to_local) {
                    probe.plane_to_local = to_local;
                    probe.local_to_plane = [&frame](const Eigen::Vector3d& p) {
                        return frame.to_plane(p);
                    };
                    const Eigen::Vector2d mid =
                        window.pixel_center(window.width / 2, window.height / 2);
                    const Eigen::Vector3d lo =
                        frame.to_local(Eigen::Vector3d(mid.x(), mid.y(), heights.lowest));
                    const Eigen::Vector3d hi =
                        frame.to_local(Eigen::Vector3d(mid.x(), mid.y(), heights.highest));
                    local_low = std::min(lo.z(), hi.z());
                    local_high = std::max(lo.z(), hi.z());
                }
                const ortho::TileBounds bounds = ortho::camera_footprint_bounds(
                    window, probe, local_low, local_high, 2);
                if (bounds.width <= 0 || bounds.height <= 0) {
                    continue;  // does not reach this window
                }
                reaching.push_back(i);
            }
            return reaching;
        };

    // -- seam editing (opt-in) -----------------------------------------------
    // The hand-drawn constraints of the named layer, and -- for a LOCAL edit --
    // the orthomosaic they edit. Everything here is empty/off by default, and the
    // block loop then runs exactly as before.
    std::vector<ortho::SeamConstraint> edit_constraints;
    std::shared_ptr<const Orthomosaic> edit_base;
    if (!options.seamlines_layer.empty()) {
        edit_constraints =
            ortho::collect_seam_constraints(*chunk, frame, grid, options.seamlines_layer);
        if (options.seamlines_base >= 0) {
            const OrthomosaicAsset* base_asset =
                chunk->orthomosaic_slot(options.seamlines_base);
            if (base_asset == nullptr || !base_asset->data || base_asset->data->empty()) {
                throw ValueError("BuildOrthomosaic: seamlines_base " +
                                 std::to_string(options.seamlines_base) +
                                 " names no orthomosaic in this chunk");
            }
            if (!(base_asset->data->raster.grid == grid) ||
                base_asset->data->labels.width() != grid.width ||
                base_asset->data->labels.height() != grid.height ||
                base_asset->data->raster.channels != 4) {
                throw ValueError("BuildOrthomosaic: seamlines_base is on a different grid from "
                                 "this run (the surface or resolution changed); rebuild "
                                 "without seamlines_base");
            }
            edit_base = base_asset->data;
        }
    }
    const int edit_radius = edit_base ? options.seamlines_edit_radius : 0;
    // The cell rectangles, [x0, x1) x [y0, y1), a local edit can change: the
    // constraints' bounding boxes grown by the edit radius (plus the band the
    // constraint rasteriser pins).
    struct ZoneRect {
        int x0;
        int y0;
        int x1;
        int y1;
    };
    std::vector<ZoneRect> edit_zones;
    for (const ortho::SeamConstraint& constraint : edit_constraints) {
        if (constraint.points.empty()) {
            continue;
        }
        double min_x = constraint.points.front().x;
        double max_x = min_x;
        double min_y = constraint.points.front().y;
        double max_y = min_y;
        for (const ortho::SeamPoint& point : constraint.points) {
            min_x = std::min(min_x, point.x);
            max_x = std::max(max_x, point.x);
            min_y = std::min(min_y, point.y);
            max_y = std::max(max_y, point.y);
        }
        const int pad = edit_radius + 2;
        edit_zones.push_back({static_cast<int>(std::floor(min_x)) - pad,
                              static_cast<int>(std::floor(min_y)) - pad,
                              static_cast<int>(std::ceil(max_x)) + pad,
                              static_cast<int>(std::ceil(max_y)) + pad});
    }
    const auto edit_zone_touches = [&edit_zones](int x0, int y0, int x1, int y1) {
        return std::any_of(edit_zones.begin(), edit_zones.end(), [=](const ZoneRect& zone) {
            return zone.x0 < x1 && x0 < zone.x1 && zone.y0 < y1 && y0 < zone.y1;
        });
    };
    // Update mode: which blocks a camera change makes stale. A block is stale
    // when its base labels name a camera that is no longer usable (disabled,
    // removed, lost its pose or image) or one the caller reports as changed, or
    // when a changed camera's footprint reaches its window.
    std::vector<std::int32_t> usable_camera_ids;
    for (const CameraEntry& entry : cameras) {
        usable_camera_ids.push_back(entry.camera_id);
    }
    std::sort(usable_camera_ids.begin(), usable_camera_ids.end());
    std::vector<std::int32_t> changed_camera_ids = options.update_cameras;
    std::sort(changed_camera_ids.begin(), changed_camera_ids.end());
    const auto block_camera_dirty = [&](int bx0, int by0, int bx1, int by1,
                                        const RasterGrid& window, int wx0, int wy0) {
        if (!edit_base) {
            return false;
        }
        std::vector<std::int32_t> base_row_labels(static_cast<std::size_t>(bx1 - bx0));
        for (int scan_row = by0; scan_row < by1; ++scan_row) {
            edit_base->labels.read_row(scan_row, bx0, bx1 - bx0, base_row_labels.data());
            for (const std::int32_t base_label : base_row_labels) {
                if (base_label < 0) {
                    continue;
                }
                if (!std::binary_search(usable_camera_ids.begin(), usable_camera_ids.end(),
                                        base_label) ||
                    std::binary_search(changed_camera_ids.begin(), changed_camera_ids.end(),
                                       base_label)) {
                    return true;
                }
            }
        }
        if (changed_camera_ids.empty()) {
            return false;
        }
        if (block_lattice.has_value()) {
            block_lattice->col_offset = wx0;
            block_lattice->row_offset = wy0;
        }
        const auto probe_map =
            make_plane_to_local(frame, window, map_surface_for(window), surface_nodata,
                                fallback_height,
                                block_lattice.has_value() ? &*block_lattice : nullptr);
        const Eigen::Vector2d probe_metres =
            frame.metres_per_plane_unit(window.pixel_center(0, window.height / 2).y());
        for (const std::size_t reach_slot : cameras_reaching(window, probe_map, probe_metres)) {
            if (std::binary_search(changed_camera_ids.begin(), changed_camera_ids.end(),
                                   cameras[reach_slot].camera_id)) {
                return true;
            }
        }
        return false;
    };
    std::size_t edit_reused_blocks = 0;
    std::size_t edit_forced_cells = 0;
    std::size_t edit_unmet_cells = 0;
    // Roof-edge mask of the (working) surface, on the surface's own grid.
    std::vector<std::uint8_t> surface_roof_mask;
    if (options.seam_roof_edges && !surface.empty()) {
        ortho::RoofEdgeOptions roof_options;
        roof_options.gradient_threshold = options.roof_gradient_threshold;
        const Eigen::Vector2d unit = frame.metres_per_plane_unit(
            surface.grid.pixel_center(0, surface.grid.height / 2).y());
        roof_options.metres_per_unit_x = unit.x();
        roof_options.metres_per_unit_y = unit.y();
        surface_roof_mask = ortho::roof_edge_mask(surface, surface_nodata, roof_options);
    }

    // The assembled output is allocated lazily by the first block that writes.
    const auto ensure_result_storage = [&]() {
        if (use_store) {
            if (result.labels.empty()) {
                result.labels = RunLengthLabels(grid.width, grid.height, -1);
            }
            return;
        }
        if (result.raster.data.empty()) {
            result.raster.data.assign(output_cells * 4U, 0);
            if (!single_piece) {
                result.labels = RunLengthLabels(grid.width, grid.height, -1);
            }
        }
    };

    // Ghosting diagnostics accumulated over every block (one INFO line at the
    // end, rather than one per block).
    std::size_t ghost_deviant_cells = 0;
    std::size_t ghost_speckles_removed = 0;
    std::size_t seam_regions_removed = 0;

    // Serpentine block order: row 0 left->right, row 1 right->left, and so on.
    // Consecutive blocks are then always horizontal neighbours, so the camera
    // set changes by one column at a time instead of completely at every row
    // wrap -- which is what lets the photo cache keep the frames the next block
    // needs. Each block still writes only its own interior, and the seam pinning
    // below is expressed in terms of the blocks already visited, not of a fixed
    // raster index, so the seams stay continuous across every block border. In
    // MOSAIC blending, though, the seam paths on odd rows can differ from the
    // old raster order: a seam inside the overlap is pinned from whichever
    // neighbour was visited first, and on an odd row that is now the RIGHT
    // neighbour instead of the left. The result is equally valid but not
    // byte-identical to the raster-order product. Average blending and anything
    // not seam-dependent are unchanged.
    //
    // `visit` is the block's position in the order the loop visits them; the
    // pinning and the "next block" prefetch both read it.
    const auto block_at = [columns](int index) {
        const int br = index / columns;
        const int pos = index % columns;
        const int bc = (br % 2 == 0) ? pos : (columns - 1 - pos);
        return std::pair<int, int>{br, bc};
    };
    // The inverse: the visit position of block (br, bc). Used by the seam
    // pinning, which must know whether a cell's block has already been visited.
    const auto visit_index_of = [columns](int br, int bc) {
        return br * columns + ((br % 2 == 0) ? bc : (columns - 1 - bc));
    };
    // -- resume: where the interrupted run stopped ---------------------------
    // The block loop's only state that outlives a block is the seam label field (the
    // seam pinning reads it) and the output store; both are on disk, so the loop restarts
    // at the first block the snapshot does not cover.
    int resume_visit = 0;
    int completed_blocks = 0;  // blocks fully done when the current iteration began
    int last_snapshot_blocks = 0;
    const std::string k_block_open = checkpoint ? checkpoint->unit_key("block_open") : std::string();
    const std::string k_blocks = checkpoint ? checkpoint->unit_key("blocks") : std::string();
    if (checkpoint && checkpoint->resumed()) {
        RunLengthLabels restored;
        const int blocks =
            load_label_snapshot(labels_snapshot_file, grid.width, grid.height, restored);
        if (blocks > 0 && blocks <= total_blocks) {
            result.labels = std::move(restored);
            resume_visit = blocks;
            log(LogLevel::Info) << "BuildOrthomosaic: resuming at block " << blocks << " of "
                                << total_blocks;
        }
    }
    completed_blocks = resume_visit;
    last_snapshot_blocks = resume_visit;
    block_index = resume_visit;
    // Save the labels and record the finished blocks, so a cancel or a crash after this
    // point resumes here.
    const auto snapshot = [&](int blocks_complete) {
        if (!checkpoint) {
            return;
        }
        if (blocks_complete > 0 && !result.labels.empty()) {
            save_label_snapshot(labels_snapshot_file, blocks_complete, result.labels);
        }
        for (int v = last_snapshot_blocks; v < blocks_complete; ++v) {
            checkpoint->mark(checkpoint->unit_key("block:" + std::to_string(v)));
        }
        checkpoint->mark(k_blocks, std::to_string(blocks_complete));
        checkpoint->forget(k_block_open);
        checkpoint->flush();
        last_snapshot_blocks = blocks_complete;
    };
    try {
    for (int visit = resume_visit; visit < total_blocks; ++visit, ++block_index) {
        completed_blocks = visit;
        const auto [br, bc] = block_at(visit);
        if (progress.is_cancelled()) {
            throw CancelledError("BuildOrthomosaic cancelled");
        }
        if (checkpoint) {
            if (visit - last_snapshot_blocks >= static_cast<int>(Checkpoint::kFlushInterval)) {
                snapshot(visit);
            }
            // On disk before the block writes anything: a crash inside it is detected.
            checkpoint->mark(k_block_open, std::to_string(visit));
            checkpoint->flush();
        }
        const int side = plan.block_cells > 0 ? plan.block_cells : std::max(grid.width, grid.height);
        const int bx0 = bc * side;
        const int by0 = br * side;
        const int bx1 = std::min(grid.width, bx0 + side);
        const int by1 = std::min(grid.height, by0 + side);
        if (bx0 >= bx1 || by0 >= by1) {
            continue;
        }
        const int margin = plan.block_cells > 0 ? plan.margin_cells : 0;
        const BlockWindow block_window = window_grid_for(bx0, by0, bx1, by1, margin);
        const RasterGrid& window = block_window.grid;
        const int wx0 = block_window.x0;
        const int wy0 = block_window.y0;

        // A local seam edit re-blends only the blocks a constraint can reach:
        // every other block is copied from the orthomosaic being edited. (A
        // single-piece run is one block, which is always processed.)
        const bool zone_hit =
            edit_zone_touches(wx0, wy0, wx0 + window.width, wy0 + window.height);
        const bool camera_dirty =
            edit_base && block_camera_dirty(bx0, by0, bx1, by1, window, wx0, wy0);
        if (edit_base && plan.block_cells > 0 && !zone_hit && !camera_dirty) {
            ensure_result_storage();
            ensure_band_storage();
            std::vector<std::int32_t> copied(static_cast<std::size_t>(bx1 - bx0));
            if (use_store) {
                // The base's block goes straight to the output store.
                std::vector<std::uint8_t> reused(static_cast<std::size_t>(bx1 - bx0) *
                                                 static_cast<std::size_t>(by1 - by0) * 4U);
                edit_base->read_window(bx0, by0, bx1 - bx0, by1 - by0, reused.data());
                output_store->write_window(bx0, by0, bx1 - bx0, by1 - by0, reused.data());
            }
            for (int row = by0; row < by1; ++row) {
                const std::size_t offset =
                    (static_cast<std::size_t>(row) * static_cast<std::size_t>(grid.width) +
                     static_cast<std::size_t>(bx0)) *
                    4U;
                if (!use_store) {
                    // read_window serves an in-memory and a store-backed base alike.
                    edit_base->read_window(bx0, row, bx1 - bx0, 1,
                                           result.raster.data.data() + offset);
                }
                // A copied block carries the base's band cells too, when both
                // sides have bands on the same grid.
                if (band_count > 0 && edit_base->band_count() == band_count) {
                    const std::size_t band_offset =
                        static_cast<std::size_t>(row) * static_cast<std::size_t>(grid.width) +
                        static_cast<std::size_t>(bx0);
                    for (int b = 0; b < band_count; ++b) {
                        const std::vector<std::uint16_t>& src =
                            edit_base->bands[static_cast<std::size_t>(b)].data;
                        std::copy_n(src.begin() + static_cast<std::ptrdiff_t>(band_offset),
                                    static_cast<std::size_t>(bx1 - bx0),
                                    result.bands[static_cast<std::size_t>(b)].data.begin() +
                                        static_cast<std::ptrdiff_t>(band_offset));
                    }
                }
                edit_base->labels.read_row(row, bx0, bx1 - bx0, copied.data());
                result.labels.write_row(row, bx0, bx1 - bx0, copied.data());
            }
            ++edit_reused_blocks;
            progress.update("seamlines", static_cast<double>(block_index + 1) /
                                             static_cast<double>(total_blocks));
            progress.update("blend", static_cast<double>(block_index + 1) /
                                         static_cast<double>(total_blocks));
            continue;
        }

        // Per-block phase timers. The loop is single-threaded, so these are
        // wall seconds; the OpenMP regions inside each phase are joined before
        // the phase returns.
        const std::size_t decodes_before = photos.misses();
        const std::size_t hits_before = photos.hits();
        const std::uint64_t tile_reads_before = photos_source.tile_reads();
        const ortho::OrthoCellCounts counts_before = ortho::ortho_cell_counts();
        const auto block_started = std::chrono::steady_clock::now();
        double t_coarse = 0.0;  // the whole label-first section (its coarse rectification is also in t_rectify)
        double t_decode = 0.0;
        double t_rectify = 0.0;
        double t_seam = 0.0;
        double t_mosaic = 0.0;
        double t_copy = 0.0;

        // Per-block plane->local map: the node lattice follows the block, so
        // a large output never carries the whole-grid map (20 B/cell).
        if (block_lattice.has_value()) {
            block_lattice->col_offset = wx0;
            block_lattice->row_offset = wy0;
        }
        cell_lattice.col_offset = wx0;
        cell_lattice.row_offset = wy0;
        const std::function<Eigen::Vector3d(const Eigen::Vector3d&)> to_local =
            make_plane_to_local(frame, window, map_surface_for(window), surface_nodata,
                                fallback_height,
                                block_lattice.has_value() ? &*block_lattice : nullptr);
        const Eigen::Vector2d metres_per_unit = frame.metres_per_plane_unit(
            window.pixel_center(0, window.height / 2).y());

        // Cameras whose footprint reaches this window. Skipping the others
        // is what makes a block cheap: their tiles would be empty anyway.
        const std::vector<std::size_t> block_cameras =
            cameras_reaching(window, to_local, metres_per_unit);

        // The surface this block rectifies on. An in-memory run uses its one
        // raster and pyramid; a streamed run reads the DEM window the block's
        // rays can touch -- the window grown by how far an occlusion march from
        // it toward each of its cameras can reach -- and builds that window's own
        // max pyramid (the skip is exact for any pyramid of the window, so the
        // output is the same bytes).
        const GeoRaster<float>* block_surface = &surface;
        const ortho::OcclusionMaxPyramid* block_pyramid = &occlusion_pyramid;
        ortho::OcclusionMaxPyramid streamed_pyramid;
        if (streamed_surface) {
            std::vector<Eigen::Vector3d> reaching_centres;
            reaching_centres.reserve(block_cameras.size());
            for (const std::size_t slot : block_cameras) {
                reaching_centres.push_back(plane_centres[slot]);
            }
            const PlaneBox reach = march_reach_box(plane_box_of(window), reaching_centres,
                                                   surface_range.lowest, surface_range.highest,
                                                   occlusion_tolerance);
            block_surface = &surface_windows->read(reach, kSurfaceWindowPadCells);
            streamed_pyramid = ortho::build_occlusion_max_pyramid(*block_surface, surface_nodata);
            block_pyramid = &streamed_pyramid;
        }

        // Keep the frames the NEXT block will want (serpentine order: the
        // block to the right, or -- at a row end -- the block directly below
        // the one just finished) near the head of the LRU, so this block's
        // decodes evict frames that are already done with rather than ones
        // the run is about to need again.
        //
        // The footprint probe reuses THIS block's plane->local map rather
        // than building the next window's: a prefetch is only an ordering
        // hint, so a map clamped to the neighbouring grid is close enough,
        // and building a second block-sized node map (20 B/cell, the largest
        // single object in the plan) beside this one would cost exactly the
        // memory the blocking exists to save.
        if (photos.budget_bytes() != 0 && visit + 1 < total_blocks) {
            const auto [next_br, next_bc] = block_at(visit + 1);
            const int nx0 = next_bc * side;
            const int ny0 = next_br * side;
            const BlockWindow next_window =
                window_grid_for(nx0, ny0, std::min(grid.width, nx0 + side),
                                std::min(grid.height, ny0 + side), margin);
            for (const std::size_t slot :
                 cameras_reaching(next_window.grid, to_local, metres_per_unit)) {
                photos_source.touch(slot);
            }
        }

        // Decode and rectify the cameras in a "cached first" order. When a block
        // needs more frames than the cache holds, an LRU fed a cyclic sequence
        // larger than itself misses on every access, so consecutive blocks get
        // almost no reuse. Fetching the frames already resident first means the
        // decodes this block pays for evict frames that are already done with,
        // not ones the block is about to read. The OUTPUT does not depend on
        // this order: each tile is assigned to its camera's position k, so the
        // label a tile carries and its place in `tiles` are exactly what they
        // were in block_cameras order.
        std::vector<std::size_t> fetch_order;
        fetch_order.reserve(block_cameras.size());
        for (std::size_t k = 0; k < block_cameras.size(); ++k) {
            if (photos_source.contains(block_cameras[k])) {
                fetch_order.push_back(k);
            }
        }
        for (std::size_t k = 0; k < block_cameras.size(); ++k) {
            if (!photos_source.contains(block_cameras[k])) {
                fetch_order.push_back(k);
            }
        }

        // -- seam continuity: the pins -----------------------------------
        // Blocks run in serpentine order, so a cell is already decided when
        // its block was visited earlier in that order. Those labels are
        // pinned: the margin keeps the seam paths continuous across a block
        // border instead of letting the neighbouring block re-decide the
        // overlap.
        //
        // Only an INNER BAND of the overlap is pinned, not the whole margin.
        // What continuity needs is the cell just outside the border: this
        // block's first output column is decided against its left neighbour,
        // so pinning one band of margin beside the block carries the earlier
        // block's decision across. The rest of the margin is at the WINDOW
        // edge, where a cell sees only half its neighbourhood, so anything
        // decided there is a boundary artefact; leaving it free keeps the
        // optimiser's context intact, and those cells are never written to
        // the output (only this block's own region is copied out).
        //
        // The pins are computed BEFORE rectification because the label-first
        // path needs them to decide which cameras to rectify at fine at all.
        // A pin names a camera id; the tile index it maps to is resolved after
        // the tiles exist (see the pin resolution below).
        std::vector<std::int32_t> seed;
        std::vector<std::uint8_t> frozen;
        // `result.labels` is allocated at the first block's interior copy,
        // which runs AFTER this pin loop, so on the very first block it is
        // still empty. There is nothing to inherit then (no earlier block has
        // run), so the pin pass is skipped entirely rather than reading an
        // empty vector.
        if (plan.block_cells > 0 && !result.labels.empty()) {
            const std::size_t window_cells =
                static_cast<std::size_t>(window.width) * static_cast<std::size_t>(window.height);
            seed.assign(window_cells, -1);
            frozen.assign(window_cells, 0);
            // The pinned band around a decided region: keep it to the part of
            // the margin the seam optimiser itself operates over, so its own
            // multi-scale pass still has free cells to work in.
            const int pin_band = std::max(1, ortho::pyramid_support_cells(plan.levels));
            // The band of this block's own region that an earlier block's
            // margin decided. It must cover the blend's read reach on BOTH
            // sides of the border: the blend at this block's first cell reads
            // `pin_band` cells to its right, and the earlier block's blend at
            // its last cell read `pin_band` cells to its left, so the shared
            // band is one support plus a small slack.
            const int shared_band = pin_band + 2;
            for (int row = 0; row < window.height; ++row) {
                for (int col = 0; col < window.width; ++col) {
                    const int gx = wx0 + col;
                    const int gy = wy0 + row;
                    // A cell is decided already when it lies in an earlier
                    // block's own region (within the band the optimiser reads
                    // across the border), OR in the band of an earlier block's
                    // margin that this block now shares. The second case is
                    // what keeps a seam continuous: the earlier block decided
                    // that band with full context and recorded it provisionally
                    // (see the copy-out below), so this block must honour it
                    // rather than re-optimise the overlap and cut the camera
                    // transition at the border.
                    //
                    // "Earlier" is in VISIT order, not raster order: under the
                    // serpentine walk a block's right neighbour may be visited
                    // before it (on an odd row), so the shared band is the
                    // side(s) whose block was already visited.
                    const int cell_block_col = gx / side;
                    const int cell_block_row = gy / side;
                    const int cell_visit = visit_index_of(cell_block_row, cell_block_col);
                    const bool earlier_block = cell_visit < visit;
                    const bool own_region = cell_visit == visit;
                    // Distance to this block's own region, in cells. An earlier
                    // block's cells are pinned only within the band nearest it;
                    // beyond that the optimiser is free again so it can carry a
                    // seam across the border rather than inherit wherever the
                    // previous window's edge happened to put one.
                    const int dx = std::max(0, std::max(bx0 - gx, gx - (bx1 - 1)));
                    const int dy = std::max(0, std::max(by0 - gy, gy - (by1 - 1)));
                    bool pin_here = false;
                    if (earlier_block) {
                        pin_here = std::max(dx, dy) <= pin_band;
                    } else if (own_region) {
                        // The shared band is the part of this block's own
                        // region that an already-visited neighbour's margin
                        // decided: the first `shared_band` columns when the
                        // left neighbour was visited earlier, the last
                        // `shared_band` columns when the right neighbour was,
                        // and the first `shared_band` rows when the block
                        // above was (the block below is never visited first
                        // in a row-major serpentine walk).
                        const bool left_earlier =
                            bc > 0 && visit_index_of(br, bc - 1) < visit;
                        const bool right_earlier =
                            bc + 1 < columns && visit_index_of(br, bc + 1) < visit;
                        const bool above_earlier =
                            br > 0 && visit_index_of(br - 1, bc) < visit;
                        pin_here = (left_earlier && gx < bx0 + shared_band) ||
                                   (right_earlier && gx >= bx1 - shared_band) ||
                                   (above_earlier && gy < by0 + shared_band);
                    }
                    if (!pin_here) {
                        continue;
                    }
                    const std::size_t wc = static_cast<std::size_t>(row) *
                                               static_cast<std::size_t>(window.width) +
                                           static_cast<std::size_t>(col);
                    const std::int32_t camera_id = result.labels.at(gx, gy);
                    // Only a cell an earlier block actually decided is a pin.
                    // An earlier block's own region is always decided (>= -1);
                    // a shared-band cell of this block's own region is decided
                    // only where an earlier block recorded a provisional camera
                    // (>= 0). The untouched sentinel is not a pin, so this block
                    // optimises those cells normally.
                    const bool decided =
                        earlier_block ? camera_id >= -1 : camera_id >= 0;
                    if (!decided) {
                        continue;
                    }
                    // The seed carries the CAMERA ID here (not a tile index):
                    // the tile index is resolved after rectification, once the
                    // label-first path knows which cameras it actually
                    // rectified. A camera id that this block does not rectify
                    // is dropped at that point.
                    seed[wc] = camera_id;
                    frozen[wc] = 1;
                }
            }
        }

        // -- seam edits: the constraints, and the frozen rest ---------------------
        // The constraint cells are pinned to their forced camera (they win over
        // an inherited pin). For a local edit, every other cell farther than the
        // edit radius from a constraint is pinned to the base orthomosaic's label,
        // unless an earlier block already pinned it. The constraints are
        // rasterised over the window grown by the radius so a constraint just
        // outside the window still defines the zone.
        std::vector<std::uint8_t> edit_cell;
        if (!edit_constraints.empty() || edit_base) {
            const std::size_t window_cells =
                static_cast<std::size_t>(window.width) * static_cast<std::size_t>(window.height);
            if (seed.size() != window_cells) {
                seed.assign(window_cells, -1);
                frozen.assign(window_cells, 0);
            }
            const int ew = window.width + 2 * edit_radius;
            const int eh = window.height + 2 * edit_radius;
            std::vector<std::int32_t> edit_labels;
            std::vector<std::uint8_t> edit_pinned;
            ortho::rasterize_seam_constraints(edit_constraints, ew, eh, wx0 - edit_radius,
                                              wy0 - edit_radius, edit_labels, edit_pinned);
            std::vector<std::uint8_t> zone;
            std::vector<std::int32_t> base_row;
            if (edit_base) {
                zone = dilate_square(edit_pinned, ew, eh, edit_radius);
                base_row.resize(static_cast<std::size_t>(window.width));
            }
            edit_cell.assign(window_cells, 0);
            for (int row = 0; row < window.height; ++row) {
                if (edit_base) {
                    edit_base->labels.read_row(wy0 + row, wx0, window.width, base_row.data());
                }
                for (int col = 0; col < window.width; ++col) {
                    const std::size_t wc = static_cast<std::size_t>(row) *
                                               static_cast<std::size_t>(window.width) +
                                           static_cast<std::size_t>(col);
                    const std::size_t e =
                        static_cast<std::size_t>(row + edit_radius) *
                            static_cast<std::size_t>(ew) +
                        static_cast<std::size_t>(col + edit_radius);
                    if (edit_pinned[e] != 0) {
                        if (!options.seamlines_release) {
                            seed[wc] = edit_labels[e];
                            frozen[wc] = 1;
                            edit_cell[wc] = 1;
                        }
                    } else if (edit_base && !camera_dirty && zone[e] == 0 && frozen[wc] == 0) {
                        seed[wc] = base_row[static_cast<std::size_t>(col)];
                        frozen[wc] = 1;
                    }
                }
            }
        }

        // -- label-first: coarse labels, then fine regions -----------------
        // Decide which cameras to rectify at fine BEFORE rectifying anything.
        // The coarse pass rectifies every block camera on a 1/S grid (about
        // 1/S^2 of the fine cost), labels it, and the fine region of each
        // camera is the coarse label region dilated by the blend's reach. A
        // camera labelled nowhere and frozen nowhere is not rectified at fine
        // at all.
        //
        // The fallbacks keep the previous path exactly: ghosting needs every
        // camera at fine (detect_ghosts compares all views), Average blending
        // averages every valid tile, and a window too small to carry a coarse
        // grid is not worth the extra pass.
        constexpr int kLabelFirstStride = 4;
        const int label_first_stride = kLabelFirstStride;
        const auto label_first_started = std::chrono::steady_clock::now();
        const double t_setup = seconds_between(block_started, label_first_started);
        const bool label_first_eligible =
            options.label_first && !options.ghosting_filter &&
            options.blending != ortho::Blending::Average &&
            window.width >= 4 * label_first_stride && window.height >= 4 * label_first_stride;

        // The fine region of each block camera, in WINDOW cells. Empty when the
        // camera is not needed at fine (or when label-first is not in use, in
        // which case every camera is rectified over the whole window).
        std::vector<FineRegion> fine_regions(block_cameras.size());
        // The coarse labels, upsampled to the fine window, when label-first ran.
        std::vector<std::int32_t> coarse_labels_fine;
        bool label_first_used = false;
        if (label_first_eligible) {
            const RasterGrid coarse = coarse_grid_for(window, label_first_stride);
            // The coarse seed/frozen from the fine ones (centre fine cell). The
            // fine seed still carries CAMERA IDS here (the tile-index resolution
            // runs after rectification), so the coarse pins are camera ids too;
            // assign_seams() on the coarse tiles resolves them to coarse tile
            // indices itself, exactly as it does for the fine pass.
            std::vector<std::int32_t> coarse_seed;
            std::vector<std::uint8_t> coarse_frozen;
            coarse_pins_from_fine(seed, frozen, window.width, window.height, label_first_stride,
                                  coarse_seed, coarse_frozen);
            // The coarse grid's own pixel_center is correct (its origin is the
            // window origin and its cell is S x the fine cell), so no lattice is
            // passed: the coarse pass only CHOOSES labels, it does not produce
            // output bytes, so the ulp-level whole-grid reproduction the lattice
            // exists for is not needed here.
            std::vector<ortho::OrthoTile> coarse_tiles(block_cameras.size());
            for (const std::size_t k : fetch_order) {
                if (progress.is_cancelled()) {
                    throw CancelledError("BuildOrthomosaic cancelled");
                }
                const CameraEntry& entry = cameras[block_cameras[k]];
                ortho::OrthoCamera camera;
                camera.calibration = entry.calibration;
                camera.R = entry.R;
                camera.t = entry.t;
                camera.image_scale = photos_source.image_scale(entry);
                camera.plane_metres_per_unit = metres_per_unit;
                if (to_local) {
                    camera.plane_to_local = to_local;
                    camera.local_to_plane = [&frame](const Eigen::Vector3d& p) {
                        return frame.to_plane(p);
                    };
                    camera.plane_centre = plane_centres[block_cameras[k]];
                }
                if (mesh_for_visibility != nullptr) {
                    camera.mesh_depth = std::make_shared<const ortho::MeshDepthMap>(
                        ortho::render_mesh_depth(*mesh_for_visibility, camera, kMeshDepthMaxSide));
                    camera.mesh_depth_tolerance = occlusion_tolerance;
                }
                const auto decode_started = std::chrono::steady_clock::now();
                ortho::ImageCropBox box;
                if (photos_source.spilled()) {
                    if (!photos_source.ensure_spilled(block_cameras[k], entry)) {
                        throw ValueError("BuildOrthomosaic: camera " +
                                         std::to_string(entry.camera_id) +
                                         " has an unreadable image");
                    }
                    box = ortho::camera_image_crop_box(
                        window, camera, photos_source.decoded_width(block_cameras[k]),
                        photos_source.decoded_height(block_cameras[k]), heights.lowest,
                        heights.highest, kCropBoxSamples, kCropBoxPadPixels);
                }
                const PhotoSource::FrameView view =
                    photos_source.frame(block_cameras[k], entry, box);
                t_decode += seconds_between(decode_started, std::chrono::steady_clock::now());
                if (view.image == nullptr || view.image->empty()) {
                    throw ValueError("BuildOrthomosaic: camera " +
                                     std::to_string(entry.camera_id) +
                                     " has an unreadable image");
                }
                camera.image = view.image;
                camera.image_origin_x = view.origin_x;
                camera.image_origin_y = view.origin_y;
                camera.image_is_crop = view.is_crop;
                camera.image_frame_width = view.frame_width;
                camera.image_frame_height = view.frame_height;
                const auto rectify_started = std::chrono::steady_clock::now();
                coarse_tiles[k] = ortho::orthorectify(
                    *block_surface, surface_nodata, coarse, camera, static_cast<int>(k),
                    occlusion_tolerance, true, &surface_range, nullptr, support,
                    block_pyramid);
                t_rectify += seconds_between(rectify_started, std::chrono::steady_clock::now());
                if (options.colour == ColourMode::Gain) {
                    ortho::apply_gain(coarse_tiles[k], gains[block_cameras[k]]);
                } else if (options.colour == ColourMode::Affine) {
                    ortho::apply_colour(coarse_tiles[k], colours[block_cameras[k]]);
                }
            }
            // Coarse labels: the same seam options, with the pyramid depth
            // reduced by log2(S) so the overall depth matches today's 2x/4x
            // levels.
            ortho::SeamOptions coarse_options;
            coarse_options.gradient_weight = options.seam_gradient_weight;
            if (!options.refine_seamlines) {
                coarse_options.iterations = 0;
            }
            int reduce = 0;
            for (int s = label_first_stride; s > 1; s >>= 1) {
                ++reduce;
            }
            coarse_options.coarse_levels = std::max(0, coarse_options.coarse_levels - reduce);
            // The coarse pins are camera ids; resolve them to coarse tile
            // indices against the coarse tiles (a camera the coarse grid does
            // not cover is dropped, exactly as the fine pass drops one).
            resolve_camera_pins(coarse_seed, coarse_frozen, block_cameras, camera_slot,
                                coarse_tiles, coarse.width);
            const std::vector<std::int32_t> coarse_labels = ortho::assign_seams(
                coarse.width, coarse.height, coarse_tiles, coarse_options,
                coarse_frozen.empty() ? nullptr : &coarse_seed,
                coarse_frozen.empty() ? nullptr : &coarse_frozen);
            // A coarse cell only samples one fine cell of its SxS group, so a
            // camera that sees a thin sliver of the window at fine resolution can
            // leave the coarse tiles entirely empty. The coarse pass then names
            // no camera anywhere and would rectify nothing at fine, dropping the
            // coverage the exhaustive path would have coloured. When it finds no
            // coverage at all, fall back to rectifying every reaching camera over
            // the whole window: that path is the reference the coarse one exists
            // to approximate, and an all-empty coarse answer has nothing to
            // approximate.
            //
            // The fallback is per BLOCK: label_first_used is re-initialised for
            // every block, so only the block(s) whose coarse pass labels nothing
            // take the whole-window fine path; blocks whose coarse pass carried
            // coverage keep their label-first regions. Memory: this path is the
            // exhaustive path the block plan already charges -- every fine tile
            // is cropped to its camera footprint within the window, and the
            // plan's window model (max_window_footprint_cells / estimate_peak_bytes)
            // counts the summed camera footprints clipped to the busiest window,
            // exactly this allocation (plus the coarse fraction and the store
            // reserve), so the fallback stays within the plan's estimated peak.
            bool coarse_covered = false;
            for (const std::int32_t label : coarse_labels) {
                if (label >= 0) {
                    coarse_covered = true;
                    break;
                }
            }
            if (!coarse_covered) {
                if (Log::enabled(LogLevel::Info)) {
                    log(LogLevel::Info)
                        << "BuildOrthomosaic: block " << block_index
                        << " coarse seam pass covered no cell; rectifying all "
                        << block_cameras.size() << " reaching camera(s) at fine";
                }
            } else {
                coarse_labels_fine = upsample_labels(coarse_labels, coarse.width, coarse.height,
                                                     window.width, window.height,
                                                     label_first_stride);
                // The fine region of each camera: its coarse label region (upsampled)
                // union its frozen cells, dilated by the blend's reach.
                //
                // The reach is the depth blend() will actually apply, which is
                // plan.levels when the plan pins one (every blocked run) and the
                // window's own level_count() otherwise (the single-piece run, where
                // plan.levels is -1). Using plan.levels directly would give the
                // single-piece run a reach of 0 and a smaller region than the same
                // grid run as one forced block, so the two would not agree.
                const int blend_levels =
                    plan.levels >= 0 ? plan.levels
                                     : ortho::pyramid_level_count(window.width, window.height);
                const int dilation = 2 * ortho::pyramid_support_cells(blend_levels) + 16 +
                                     2 * label_first_stride;
                for (std::size_t k = 0; k < block_cameras.size(); ++k) {
                    fine_regions[k] = fine_region_for(
                        static_cast<int>(k), cameras[block_cameras[k]].camera_id,
                        coarse_labels_fine, seed, frozen, window.width, window.height, dilation);
                }
                label_first_used = true;
            }
        }

        t_coarse = seconds_between(label_first_started, std::chrono::steady_clock::now());
        std::vector<ortho::OrthoTile> tiles(block_cameras.size());
        std::size_t rectified = 0;
        for (const std::size_t k : fetch_order) {
            if (progress.is_cancelled()) {
                throw CancelledError("BuildOrthomosaic cancelled");
            }
            // Label-first: a camera needed nowhere at fine is not rectified at
            // all; its tile stays empty, so blend and seams skip it.
            if (label_first_used && fine_regions[k].empty()) {
                continue;
            }
            const CameraEntry& entry = cameras[block_cameras[k]];
            ortho::OrthoCamera camera;
            camera.calibration = entry.calibration;
            camera.R = entry.R;
            camera.t = entry.t;
            camera.image_scale = photos_source.image_scale(entry);
            camera.plane_metres_per_unit = metres_per_unit;
            if (to_local) {
                camera.plane_to_local = to_local;
                camera.local_to_plane = [&frame](const Eigen::Vector3d& p) {
                    return frame.to_plane(p);
                };
                camera.plane_centre = plane_centres[block_cameras[k]];
            }
            if (mesh_for_visibility != nullptr) {
                camera.mesh_depth = std::make_shared<const ortho::MeshDepthMap>(
                    ortho::render_mesh_depth(*mesh_for_visibility, camera, kMeshDepthMaxSide));
                camera.mesh_depth_tolerance = occlusion_tolerance;
            }
            // The part of the photograph this block can read. With the spill
            // active the crop box is computed from the window's ground footprint
            // (the same projection the rectifier uses) and only those tiles are
            // read; without it the whole frame is handed over, origin 0, exactly
            // as before. The box is padded past the bilinear support so a pixel
            // the rectifier reads is always inside it (out-of-crop reads stay 0).
            // The photo fetch (decode on a miss, or a tile read) is the "decode"
            // phase the timing line reports.
            const auto decode_started = std::chrono::steady_clock::now();
            ortho::ImageCropBox box;
            if (photos_source.spilled()) {
                // Decode and spill the frame first, so its decoded size is known
                // for the box clamp. This is the run's one decode of this photo.
                if (!photos_source.ensure_spilled(block_cameras[k], entry)) {
                    throw ValueError("BuildOrthomosaic: camera " +
                                     std::to_string(entry.camera_id) +
                                     " has an unreadable image");
                }
                // The box projects the window's ground footprint at the DEM's
                // lowest and highest heights. Those are PLANE heights: the box
                // builds each ground point in the plane frame and maps it through
                // plane_to_local itself, exactly as the rectifier does, so the
                // heights must be in the same frame as the grid's x/y.
                box = ortho::camera_image_crop_box(
                    window, camera, photos_source.decoded_width(block_cameras[k]),
                    photos_source.decoded_height(block_cameras[k]), heights.lowest,
                    heights.highest, kCropBoxSamples, kCropBoxPadPixels);
            }
            const PhotoSource::FrameView view =
                photos_source.frame(block_cameras[k], entry, box);
            t_decode += seconds_between(decode_started, std::chrono::steady_clock::now());
            if (view.image == nullptr || view.image->empty()) {
                throw ValueError("BuildOrthomosaic: camera " +
                                 std::to_string(entry.camera_id) +
                                 " has an unreadable image");
            }
            camera.image = view.image;
            camera.image_origin_x = view.origin_x;
            camera.image_origin_y = view.origin_y;
            camera.image_is_crop = view.is_crop;
            camera.image_frame_width = view.frame_width;
            camera.image_frame_height = view.frame_height;
            // Opt-in multiband: hand the rectifier the camera's band planes so
            // it samples every band at the same (u, v) as the display colour.
            // The band planes are the FULL-resolution source, so the rectifier
            // reads them at image_scale 1 with no crop origin; the display
            // image may be a scaled decode or a crop, but the geometry (u, v)
            // is in full-resolution sensor coordinates either way.
            const BandImage* band_source = nullptr;
            if (band_cache != nullptr) {
                band_source = &band_cache->get(block_cameras[k], entry);
                camera.bands = band_source;
                camera.band_bits = band_bits;
            }
            const auto rectify_started = std::chrono::steady_clock::now();
            if (label_first_used) {
                // Rectify only the camera's fine region: a sub-grid of the
                // window equal to its bbox, on the SAME lattice, so the cells
                // are identical to the whole-window rectification. The result
                // is placed into the tile with x0/y0 relative to the WINDOW,
                // which is what blend and seams expect.
                const FineRegion& region = fine_regions[k];
                RasterGrid sub;
                sub.pixel_size_x = window.pixel_size_x;
                sub.pixel_size_y = window.pixel_size_y;
                sub.origin_x = window.origin_x +
                               static_cast<double>(region.x0) * window.pixel_size_x;
                sub.origin_y = window.origin_y -
                               static_cast<double>(region.y0) * window.pixel_size_y;
                sub.width = region.x1 - region.x0;
                sub.height = region.y1 - region.y0;
                // The sub-grid's lattice: the window's lattice shifted by the
                // region origin, so cell (col, row) of the sub-grid is window
                // cell (col + region.x0, row + region.y0) and evaluates on the
                // same parent lattice. It is passed ALWAYS, not only for a
                // blocked run: the sub-grid's own origin is a derived value
                // (window.origin_x + region.x0 * pixel_size), so its pixel_center
                // differs from the parent lattice in the last bit. Evaluating on
                // the parent lattice is what makes a cropped tile byte-identical
                // to the same cells of a whole-window rectification, which is
                // the single-piece run's contract.
                ortho::OrthoCellLattice sub_lattice;
                sub_lattice.origin_x = grid.origin_x;
                sub_lattice.origin_y = grid.origin_y;
                sub_lattice.col_offset = wx0 + region.x0;
                sub_lattice.row_offset = wy0 + region.y0;
                ortho::OrthoTile sub_tile = ortho::orthorectify(
                    *block_surface, surface_nodata, sub, camera, static_cast<int>(k),
                    occlusion_tolerance, true, &surface_range, &sub_lattice, support,
                    block_pyramid);
                // Place the sub-tile into the window tile: its x0/y0 are relative
                // to the sub-grid, so add the region origin. Intersect with the
                // tile's own footprint crop (the sub-tile is already cropped to
                // the camera's footprint within the sub-grid, so this is a
                // straight copy).
                ortho::OrthoTile& tile = tiles[k];
                tile.camera = static_cast<int>(k);
                tile.x0 = sub_tile.x0 + region.x0;
                tile.y0 = sub_tile.y0 + region.y0;
                tile.width = sub_tile.width;
                tile.height = sub_tile.height;
                tile.rgb = std::move(sub_tile.rgb);
                tile.valid = std::move(sub_tile.valid);
                tile.score = std::move(sub_tile.score);
                // The band planes are cropped to the same sub-grid, so they
                // move across unchanged (empty when the camera has no bands).
                tile.bands = std::move(sub_tile.bands);
            } else {
                tiles[k] = ortho::orthorectify(
                    *block_surface, surface_nodata, window, camera, static_cast<int>(k),
                    occlusion_tolerance, true, &surface_range,
                    plan.block_cells > 0 ? &cell_lattice : nullptr, support,
                    block_pyramid);
            }
            t_rectify += seconds_between(rectify_started, std::chrono::steady_clock::now());
            // Apply the camera's precomputed correction to the tile just
            // rectified, BEFORE the seam labeller reads it. The model is a
            // whole-flight constant (see estimate_camera_gains /
            // estimate_camera_colours), so a block and the whole grid apply
            // exactly the same coefficients and no block border disagrees.
            // Applying here rather than after the blend is what makes the
            // seam cost see corrected colours, which is the point of the
            // stage: a seam chosen on uncorrected colour is chosen for the
            // wrong reason.
            if (options.colour == ColourMode::Gain) {
                ortho::apply_gain(tiles[k], gains[block_cameras[k]]);
            } else if (options.colour == ColourMode::Affine) {
                ortho::apply_colour(tiles[k], colours[block_cameras[k]]);
            }
            ++rectified;
            progress.update("rectify",
                            (static_cast<double>(block_index) +
                             static_cast<double>(rectified) /
                                 static_cast<double>(block_cameras.size())) /
                                static_cast<double>(total_blocks));
        }

        // -- multi-view ghosting filter ----------------------------------
        // Built AFTER rectification and the colour correction, so the
        // consensus compares the same corrected colours the seam labeller
        // and the blender see. The masks live until this block's blend.
        std::vector<std::vector<std::uint8_t>> deviant_masks;
        if (options.ghosting_filter) {
            const ortho::GhostOptions ghost_options;
            deviant_masks =
                ortho::detect_ghosts(window.width, window.height, tiles, ghost_options);
            for (const auto& mask : deviant_masks) {
                for (const std::uint8_t value : mask) {
                    ghost_deviant_cells += value != 0 ? 1U : 0U;
                }
            }
        }

        // -- resolve the pins to tile indices ----------------------------
        // The pin pass above recorded CAMERA IDS in `seed` (it ran before the
        // tiles existed, so it could not know which cameras label-first would
        // rectify). Resolve each to this block's tile index now, dropping a pin
        // whose camera this block did not rectify or whose tile does not cover
        // the cell. A dropped pin is not applied at all, so the cell is
        // optimised normally.
        const auto seam_started = std::chrono::steady_clock::now();
        if (!frozen.empty()) {
            resolve_camera_pins(seed, frozen, block_cameras, camera_slot, tiles, window.width);
        }
        if (!edit_cell.empty()) {
            // A forced cell whose camera does not see it (or is disabled) cannot
            // be honoured: its pin was dropped above.
            std::size_t forced = 0;
            std::size_t unmet = 0;
            for (std::size_t wc = 0; wc < edit_cell.size(); ++wc) {
                if (edit_cell[wc] != 0) {
                    ++forced;
                    unmet += frozen[wc] == 0 ? 1U : 0U;
                }
            }
            edit_forced_cells += forced;
            edit_unmet_cells += unmet;
            if (unmet != 0) {
                log(LogLevel::Warn) << "BuildOrthomosaic: block " << block_index << ": " << unmet
                                    << " of " << forced
                                    << " constrained cell(s) could not take their camera (it "
                                       "does not see them or is not enabled)";
            }
        }

        std::vector<std::int32_t> labels;
        ortho::SeamOptions seam_options;
        seam_options.gradient_weight = options.seam_gradient_weight;
        if (!options.refine_seamlines) {
            seam_options.iterations = 0;
        }
        if (options.ghosting_filter) {
            seam_options.avoid = &deviant_masks;
        }
        // Roof-edge snapping (opt-in): the surface's edge mask resampled onto
        // this window's cells (nearest surface cell).
        std::vector<std::uint8_t> window_roof_mask;
        if (!surface_roof_mask.empty()) {
            window_roof_mask.assign(
                static_cast<std::size_t>(window.width) * static_cast<std::size_t>(window.height),
                0);
            for (int row = 0; row < window.height; ++row) {
                for (int col = 0; col < window.width; ++col) {
                    const Eigen::Vector2d centre = window.pixel_center(col, row);
                    const Eigen::Vector2d px = surface.grid.to_pixel(centre.x(), centre.y());
                    const int sc = static_cast<int>(std::floor(px.x()));
                    const int sr = static_cast<int>(std::floor(px.y()));
                    if (surface.grid.contains_pixel(sc, sr)) {
                        window_roof_mask[static_cast<std::size_t>(row) *
                                             static_cast<std::size_t>(window.width) +
                                         static_cast<std::size_t>(col)] =
                            surface_roof_mask[static_cast<std::size_t>(sr) *
                                                  static_cast<std::size_t>(surface.grid.width) +
                                              static_cast<std::size_t>(sc)];
                    }
                }
            }
            seam_options.roof_edges = &window_roof_mask;
        }
        if (label_first_used) {
            // The coarse level already chose which camera covers each area; the
            // fine tiles exist only near their own regions. Polish the upsampled
            // coarse labels with the same full-resolution ICM sweeps
            // assign_seams() would run, starting from the coarse labelling.
            labels = ortho::refine_seams(window.width, window.height, tiles, coarse_labels_fine,
                                         seam_options, frozen.empty() ? nullptr : &seed,
                                         frozen.empty() ? nullptr : &frozen);
        } else {
            labels = ortho::assign_seams(window.width, window.height, tiles, seam_options,
                                        frozen.empty() ? nullptr : &seed,
                                        frozen.empty() ? nullptr : &frozen);
        }

        // Blocks run in serpentine order and the overlap is pinned, so every
        // inherited cell must still carry the label the earlier block
        // decided. A change here would be a seam restarting at a block
        // border, which is exactly what the pin exists to prevent.
        std::size_t pinned_cells = 0;
        std::size_t pinned_changed = 0;
        if (!frozen.empty()) {
            for (std::size_t wc = 0; wc < frozen.size(); ++wc) {
                if (frozen[wc] == 0) {
                    continue;
                }
                ++pinned_cells;
                if (labels[wc] != seed[wc]) {
                    // The pin is a hard constraint on a cell this window can
                    // render, so this is an optimiser bug rather than a
                    // legitimate drop. Restore the earlier block's decision:
                    // the seam must not restart, and the cell is only in this
                    // block's margin so its colour is not written either way.
                    ++pinned_changed;
                    labels[wc] = seed[wc];
                }
            }
        }
        if (pinned_changed != 0) {
            log(LogLevel::Warn) << "BuildOrthomosaic: block " << block_index << " changed "
                                << pinned_changed << " of " << pinned_cells
                                << " inherited seam labels";
        }
        // A ghost cut out by the seam cost can leave a one-camera island
        // of the wrong label where the object's edge meets the seam. The
        // speckle pass relabels such islands to a neighbouring label that is
        // valid at every cell; pinned margin cells are never touched.
        if (options.ghosting_filter) {
            const ortho::GhostOptions ghost_options;
            ghost_speckles_removed += static_cast<std::size_t>(ortho::filter_label_speckles(
                window.width, window.height, tiles, labels,
                frozen.empty() ? nullptr : &frozen, ghost_options.min_component_cells,
                &deviant_masks));
        }
        // Topology polish: merge seam regions smaller than the requested
        // size into a neighbouring label. Runs AFTER the ghosting pass (so
        // it can also smooth the islands that pass leaves behind) and reuses
        // the same pinned margin cells, which it never relabels. A null
        // `deviant` scopes it to every island, not only ghosting artefacts.
        if (options.seam_min_region > 0) {
            // filter_label_speckles works on this window only, so a region can
            // never be larger than its cell count: cap the bound (in 64-bit,
            // so the width*height product cannot overflow the int parameter).
            const std::int64_t window_cells =
                static_cast<std::int64_t>(window.width) *
                static_cast<std::int64_t>(window.height);
            const int region_cap = static_cast<int>(
                std::min<std::int64_t>(options.seam_min_region, window_cells));
            const std::size_t removed = static_cast<std::size_t>(ortho::filter_label_speckles(
                window.width, window.height, tiles, labels,
                frozen.empty() ? nullptr : &frozen, region_cap, nullptr));
            seam_regions_removed += removed;
            if (Log::enabled(LogLevel::Info)) {
                log(LogLevel::Info) << "BuildOrthomosaic: block " << block_index
                                    << " merged " << removed << " small seam region(s)";
            }
        }
        t_seam = seconds_between(seam_started, std::chrono::steady_clock::now());
        progress.update("seamlines",
                        static_cast<double>(block_index + 1) /
                            static_cast<double>(total_blocks));

        const auto mosaic_started = std::chrono::steady_clock::now();
        const ortho::OrthoMosaic mosaic =
            ortho::blend(window.width, window.height, tiles, labels, options.blending,
                         plan.levels, options.ghosting_filter ? &deviant_masks : nullptr,
                         options.gpu_blend);
        // Opt-in multiband: blend every band with the SAME labels and the same
        // operator, so a band cell is blended from exactly the cameras (and
        // weights) the display cell was. This is a separate pass that reuses
        // the computed labels; the display blend above is untouched.
        std::vector<GeoRaster<std::uint16_t>> band_mosaic;
        if (band_count > 0) {
            band_mosaic = ortho::blend_bands(window.width, window.height, tiles, labels,
                                             options.blending, band_count, plan.levels);
        }
        t_mosaic = seconds_between(mosaic_started, std::chrono::steady_clock::now());
        progress.update("blend", static_cast<double>(block_index + 1) /
                                     static_cast<double>(total_blocks));

        // Label-first diagnostics: how many cameras were rectified at fine out
        // of those touching the window, and how many fine cells the coarse
        // labelling left to the polish. One line per block at INFO.
        if (label_first_used && Log::enabled(LogLevel::Info)) {
            std::size_t fine_rectified = 0;
            for (const FineRegion& region : fine_regions) {
                fine_rectified += region.empty() ? 0U : 1U;
            }
            log(LogLevel::Info) << "BuildOrthomosaic: block " << block_index << " label-first "
                                << fine_rectified << "/" << block_cameras.size()
                                << " cameras rectified at fine (stride " << label_first_stride
                                << ")";
        }

        // Copy the interior only: the margin exists to make the seams and
        // the blend continuous, it is not part of this block's output.
        const auto copy_started = std::chrono::steady_clock::now();
        ensure_result_storage();
        ensure_band_storage();
        // The single-piece path assembles a dense label vector (one block over
        // the whole grid) and converts it to runs after the loop; the blocked
        // path writes each block's interior rows straight into the run
        // container.
        if (single_piece) {
            dense_labels.assign(output_cells, -1);
        }
        std::vector<std::int32_t> row_labels(static_cast<std::size_t>(bx1 - bx0));
        // A store-backed run stages the block's interior in one buffer and writes
        // it to the store in a single window after the rows are copied.
        std::vector<std::uint8_t> block_rgba;
        if (use_store) {
            block_rgba.resize(static_cast<std::size_t>(bx1 - bx0) *
                              static_cast<std::size_t>(by1 - by0) * 4U);
        }
        for (int row = by0; row < by1; ++row) {
            const std::size_t window_row =
                static_cast<std::size_t>(row - wy0) * static_cast<std::size_t>(window.width);
            const std::size_t output_row =
                static_cast<std::size_t>(row) * static_cast<std::size_t>(grid.width);
            for (int col = bx0; col < bx1; ++col) {
                const std::size_t wc = window_row + static_cast<std::size_t>(col - wx0);
                const std::size_t oc = output_row + static_cast<std::size_t>(col);
                const std::int32_t label = mosaic.labels[wc];
                const std::int32_t camera_id =
                    label >= 0 ? cameras[block_cameras[static_cast<std::size_t>(label)]]
                                     .camera_id
                               : -1;
                if (single_piece) {
                    dense_labels[oc] = camera_id;
                } else {
                    row_labels[static_cast<std::size_t>(col - bx0)] = camera_id;
                }
                std::uint8_t* const pixel =
                    use_store ? block_rgba.data() +
                                    (static_cast<std::size_t>(row - by0) *
                                         static_cast<std::size_t>(bx1 - bx0) +
                                     static_cast<std::size_t>(col - bx0)) *
                                        4U
                              : result.raster.data.data() + oc * 4;
                pixel[0] = mosaic.rgb[wc * 3 + 0];
                pixel[1] = mosaic.rgb[wc * 3 + 1];
                pixel[2] = mosaic.rgb[wc * 3 + 2];
                pixel[3] = mosaic.valid[wc] != 0 ? 255 : 0;
                // Opt-in multiband: copy this block's interior band cells. A
                // cell the display mosaic left invalid stays 0 in every band.
                if (band_count > 0 && mosaic.valid[wc] != 0) {
                    for (int b = 0; b < band_count; ++b) {
                        result.bands[static_cast<std::size_t>(b)].data[oc] =
                            band_mosaic[static_cast<std::size_t>(b)].data[wc];
                    }
                }
            }
            if (!single_piece) {
                result.labels.write_row(row, bx0, bx1 - bx0, row_labels.data());
            }
        }
        if (use_store) {
            output_store->write_window(bx0, by0, bx1 - bx0, by1 - by0, block_rgba.data());
        }
        t_copy = seconds_between(copy_started, std::chrono::steady_clock::now());
        // A store-backed run exists to bound the resident set: hand the block's
        // freed temporaries back before the next block allocates its own.
        if (use_store) {
            platform::release_free_memory();
        }

        // One INFO line per block: the phase split that says where a starved
        // run's time goes. `decodes`/`hits` are this block's cache misses and
        // hits; the times are wall seconds for this block.
        if (Log::enabled(LogLevel::Info)) {
            const ortho::OrthoCellCounts counts = ortho::ortho_cell_counts();
            log(LogLevel::Info)
                << "BuildOrthomosaic: block " << block_index
                << " cells=" << counts.cells - counts_before.cells
                << " valid=" << counts.valid - counts_before.valid
                << " no_ground=" << counts.no_ground - counts_before.no_ground
                << " grazing=" << counts.grazing - counts_before.grazing
                << " off_image=" << counts.off_image - counts_before.off_image
                << " hidden=" << counts.hidden - counts_before.hidden
                << " occluded=" << counts.occluded - counts_before.occluded
                << " stretched=" << counts.stretched - counts_before.stretched
                << " march_samples=" << counts.march_samples - counts_before.march_samples
                << " tile_reads=" << photos_source.tile_reads() - tile_reads_before
                << " tile_cache_mb=" << photos_source.tile_cache_bytes() / (1024U * 1024U)
                << " peak_rss_mb=" << platform::peak_resident_set_bytes() / (1024U * 1024U)
                << " t_setup=" << t_setup << "s t_label_first=" << t_coarse << "s";
            log(LogLevel::Info) << "BuildOrthomosaic: block " << block_index << " pinned="
                                << pinned_cells << " conflicts=" << pinned_changed
                                << " cameras=" << block_cameras.size()
                                << " decodes=" << (photos.misses() - decodes_before)
                                << " hits=" << (photos.hits() - hits_before)
                                << " t_decode=" << t_decode << "s t_rectify=" << t_rectify
                                << "s t_seam=" << t_seam << "s t_mosaic=" << t_mosaic
                                << "s t_copy=" << t_copy << "s rss_mb="
                                << platform::current_resident_set_bytes() / (1024U * 1024U)
                                << " footprint_mb="
                                << platform::current_footprint_bytes() / (1024U * 1024U)
                                << " labels_bytes=" << result.labels.memory_bytes()
                                << " photo_cache_bytes=" << photos.budget_bytes();
        }
        timing.decode += t_decode;
        timing.rectify += t_rectify;
        timing.seam += t_seam;
        timing.mosaic += t_mosaic;
        timing.copy += t_copy;

        // Record this block's seam decision in the margin it decided but does
        // not own, for the neighbours that will be visited LATER (in the
        // serpentine order) and will pin it: the right margin when the block
        // to the right is still to come, the left margin when the block to
        // the left is, and the bottom margin when the block below is. These
        // cells belong to later blocks, which overwrite them when they run,
        // so the final labels and colours are unchanged; the record only lets
        // the next block pin the seam across the shared border instead of
        // re-optimising the overlap and cutting the camera transition there.
        // Only the band the next block pins is recorded, and only where this
        // block actually decided a camera (a cell no camera covers is left at
        // the sentinel, so the next block optimises it normally).
        if (plan.block_cells > 0) {
            // Record at least as far as the next block will pin (its shared
            // band), so the record always covers the cells that block reads.
            const int record_band =
                std::max(1, ortho::pyramid_support_cells(plan.levels)) + 2;
            // Record one contiguous column span of one output row. The span is
            // read from the run container, the decided cells overwritten, and
            // the span written back, so a cell no camera covers keeps its
            // sentinel and a cell an earlier block recorded keeps that value.
            std::vector<std::int32_t> span;
            const auto record_span = [&](int row, int col_begin, int col_end) {
                if (col_begin >= col_end) {
                    return;
                }
                span.resize(static_cast<std::size_t>(col_end - col_begin));
                result.labels.read_row(row, col_begin, col_end - col_begin, span.data());
                for (int col = col_begin; col < col_end; ++col) {
                    const std::size_t wc =
                        static_cast<std::size_t>(row - wy0) *
                            static_cast<std::size_t>(window.width) +
                        static_cast<std::size_t>(col - wx0);
                    const std::int32_t label = mosaic.labels[wc];
                    if (label < 0) {
                        continue;  // nothing decided here; leave the sentinel
                    }
                    span[static_cast<std::size_t>(col - col_begin)] =
                        cameras[block_cameras[static_cast<std::size_t>(label)]].camera_id;
                }
                result.labels.write_row(row, col_begin, col_end - col_begin, span.data());
            };
            const bool right_later =
                bc + 1 < columns && visit_index_of(br, bc + 1) > visit;
            const bool left_later = bc > 0 && visit_index_of(br, bc - 1) > visit;
            const bool below_later = br + 1 < rows && visit_index_of(br + 1, bc) > visit;
            if (right_later) {
                for (int row = by0; row < by1; ++row) {
                    record_span(row, bx1, std::min(grid.width, bx1 + record_band));
                }
            }
            if (left_later) {
                for (int row = by0; row < by1; ++row) {
                    record_span(row, std::max(0, bx0 - record_band), bx0);
                }
            }
            if (below_later) {
                for (int row = by1; row < std::min(grid.height, by1 + record_band); ++row) {
                    record_span(row, bx0, bx1);
                }
            }
        }
    }

    } catch (const CancelledError&) {
        // Between blocks (or inside one, before it wrote anything) the labels and the
        // store agree: keep the blocks finished so far.
        if (checkpoint) {
            try {
                snapshot(completed_blocks);
            } catch (const Error& e) {
                log(LogLevel::Warn) << "BuildOrthomosaic: could not save the resume point: "
                                    << e.what();
            }
        }
        throw;
    }
    if (checkpoint) {
        // Every block is done. The hole fill below rewrites the store in place, so mark
        // the point of no return first.
        snapshot(total_blocks);
        checkpoint->mark(checkpoint->unit_key("tail_open"), "1");
        checkpoint->flush();
    }

    // The single-piece path assembled a dense label vector; convert it to the
    // run container now that the one block is done, then release the dense copy
    // so the fill stage's peak matches the planner's run-length allowance.
    if (single_piece) {
        result.labels = RunLengthLabels::from_dense(grid.width, grid.height, dense_labels);
        dense_labels.clear();
        dense_labels.shrink_to_fit();
    }

    // Report the assembled labels' actual run-container footprint against the
    // planner's allowance, so a run whose seams are far more fragmented than the
    // model assumed is visible (and warns) rather than silently over budget.
    if (Log::enabled(LogLevel::Info)) {
        const double allowance =
            static_cast<double>(output_cells) * kBytesPerCellAssembledLabels;
        const double actual = static_cast<double>(result.labels.memory_bytes());
        log(LogLevel::Info) << "BuildOrthomosaic: assembled labels "
                            << platform::format_gb(actual) << " (run-length, allowance "
                            << platform::format_gb(allowance) << ")";
        if (actual > allowance) {
            log(LogLevel::Warn) << "BuildOrthomosaic: assembled labels used "
                                << platform::format_gb(actual) << ", above the "
                                << platform::format_gb(allowance)
                                << " run-length allowance";
        }
    }

    if (options.ghosting_filter && Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "BuildOrthomosaic: ghosting filter marked "
                            << ghost_deviant_cells
                            << " deviant camera-cell(s) and removed "
                            << ghost_speckles_removed << " speckle component(s)";
    }
    record_block_run_stats(static_cast<std::size_t>(total_blocks), edit_reused_blocks,
                           static_cast<std::size_t>(resume_visit));
    if (!options.seamlines_layer.empty() && Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "BuildOrthomosaic: seam constraints from layer \""
                            << options.seamlines_layer << "\": " << edit_constraints.size()
                            << " shape(s), " << edit_forced_cells << " cell(s) forced, "
                            << edit_unmet_cells << " not honoured"
                            << (edit_base ? ", " + std::to_string(edit_reused_blocks) +
                                                " block(s) copied from orthomosaic " +
                                                std::to_string(options.seamlines_base)
                                          : std::string{});
    }
    if (options.seam_min_region > 0 && Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "BuildOrthomosaic: merged " << seam_regions_removed
                            << " small seam region(s) (seam_min_region="
                            << options.seam_min_region << ")";
    }

    const auto fill_started = std::chrono::steady_clock::now();
    if (options.fill_holes) {
        // Fill interior nodata holes in each colour channel from the
        // surroundings, ONCE on the assembled raster: `interior_only` decides
        // reachability from the output's own border, which a block cannot know.
        // Natural-neighbour keeps the colour smooth across the seams the hole
        // borders. Filled cells become opaque, otherwise the option would be
        // invisible in any RGBA export.
        elevation::HoleFillOptions fill;
        fill.method = elevation::HoleFill::NaturalNeighbour;
        fill.interior_only = true;
        // fill_holes == true means EVERY interior hole is completed: a hole the
        // survey enclosed is a place the ortho should show, and a user who asks
        // for hole filling expects the whole interior filled, not a size-gated
        // subset. (The reported dark smudges were not hole fills -- they were the
        // multiband blend's low-frequency attenuation at a validity boundary,
        // fixed in blend.cpp -- so this stage stays a plain interior fill.)
        // Smooth always runs: for "texture" it is both the initial image the
        // exemplar completion starts from and the fallback for a hole it
        // cannot source. Record which cells it is about to change so the
        // texture pass touches exactly those and no pre-existing pixels.
        const bool use_texture = options.hole_fill_method == HoleFillMethod::Texture;
        std::vector<std::uint8_t> was_hole;
        if (use_store) {
            // Texture completion needs the whole grid and was refused up front;
            // the smooth fill runs window by window straight on the store.
            ortho::detail::fill_smooth_rgba_holes_store(*output_store, fill);
        } else if (use_texture) {
            was_hole.assign(output_cells, 0);
            for (std::size_t i = 0; i < output_cells; ++i) {
                was_hole[i] = result.raster.data[i * 4 + 3] == 0 ? 1 : 0;
            }
        }
        // One validity snapshot for all three channels: rebuilding it per
        // channel would read the alpha this loop sets, so after channel 0 every
        // filled cell would look valid and G and B would stay 0 (red holes).
        // Tiled: the same fill runs one (tile + margin) window at a time, so a
        // large grid no longer needs ~21 B per cell of fill scratch. A grid that
        // fits one window takes the global path inside and is byte-identical.
        if (!use_store) {
            ortho::detail::fill_smooth_rgba_holes_tiled(grid.width, grid.height,
                                                        result.raster.data, fill);
        }
        if (use_texture && !use_store) {
            // The mask is exactly the cells the smooth pass just filled: a
            // pre-existing pixel (opaque before this stage) is never touched.
            std::vector<std::uint8_t> mask(output_cells, 0);
            for (std::size_t i = 0; i < output_cells; ++i) {
                mask[i] =
                    was_hole[i] != 0 && result.raster.data[i * 4 + 3] != 0 ? 1 : 0;
            }
            const ortho::TextureFillReport report = ortho::texture_fill(
                grid.width, grid.height, result.raster.data, mask, ortho::TextureFillOptions{});
            if (Log::enabled(LogLevel::Info)) {
                log(LogLevel::Info) << "BuildOrthomosaic: texture hole fill completed "
                                    << report.filled_cells << " of " << report.components
                                    << " component(s), skipped " << report.skipped_large;
            }
        }
    }
    timing.fill = seconds_between(fill_started, std::chrono::steady_clock::now());
    result.set_epsg(frame.epsg());
#if defined(ALPHASHAPE_USE_PROJ)
    if (!frame.is_local()) {
        result.crs.wkt = frame.crs().to_wkt();
    }
#endif
    result.surface = options.surface;
    progress.update("finalize", 1.0);

    if (Log::enabled(LogLevel::Info)) {
        std::size_t covered = 0;
        if (use_store) {
            // Count the opaque cells band by band; the grid is never resident.
            constexpr int kCountBandRows = 128;
            std::vector<std::uint8_t> band(static_cast<std::size_t>(grid.width) *
                                           static_cast<std::size_t>(kCountBandRows) * 4U);
            for (int y0 = 0; y0 < grid.height; y0 += kCountBandRows) {
                const int band_rows_here = std::min(kCountBandRows, grid.height - y0);
                output_store->read_window(0, y0, grid.width, band_rows_here, std::uint8_t{0}, band.data());
                const std::size_t band_cells =
                    static_cast<std::size_t>(grid.width) * static_cast<std::size_t>(band_rows_here);
                for (std::size_t i = 0; i < band_cells; ++i) {
                    covered += band[i * 4 + 3] != 0 ? 1U : 0U;
                }
            }
        } else {
            for (std::size_t i = 0; i < output_cells; ++i) {
                covered += result.raster.data[i * 4 + 3] != 0 ? 1U : 0U;
            }
        }
        log(LogLevel::Info) << "BuildOrthomosaic: " << grid.width << "x" << grid.height
                            << " cells at " << format_number(resolution) << " m, " << covered
                            << " covered, blending " << params.get_string("blending_mode")
                            << ", blocks " << columns << "x" << rows << " of "
                            << plan.block_cells << " (+" << plan.margin_cells
                            << " margin), epsg " << result.epsg();
        // Decode accounting: a cache too small for the flight shows up here as
        // decodes well above the camera count, which is the number to watch if a
        // future change to the plan or the block order starts thrashing. With the
        // disk spill active the decodes should equal the camera count (one per
        // photograph), and the tile reads / spill bytes say what the disk did.
        std::ostringstream decode_line;
        decode_line << "BuildOrthomosaic: photographs decoded " << photos.misses() << " of "
                    << (photos.hits() + photos.misses()) << " (cache "
                    << platform::format_gb(static_cast<double>(photos.budget_bytes())) << ", "
                    << cameras.size() << " cameras";
        if (spill != nullptr) {
            decode_line << "; tiles read " << spill->tiles_read() << ", spill "
                        << platform::format_gb(static_cast<double>(spill->spill_bytes()));
        }
        decode_line << "; out-of-crop reads " << ortho::out_of_crop_read_count() << ")";
        log(LogLevel::Info) << decode_line.str();
        // Phase totals across the whole run. The block loop is single-threaded,
        // so every figure is WALL seconds (the OpenMP regions inside a phase are
        // joined before it returns), not summed thread time. `decodes per photo`
        // is the thrash ratio: 1.0 means each photograph was decoded once.
        const double frame_bytes = 3.0 * std::max(1.0, scaled_photo_cells(decode_denom));
        const double cache_frames =
            frame_bytes > 0.0 ? static_cast<double>(photos.budget_bytes()) / frame_bytes : 0.0;
        const double ortho_seconds = timing.decode + timing.rectify + timing.seam +
                                     timing.mosaic + timing.copy + timing.colour + timing.fill;
        const auto pct = [ortho_seconds](double part) {
            return ortho_seconds > 0.0 ? 100.0 * part / ortho_seconds : 0.0;
        };
        log(LogLevel::Info) << "BuildOrthomosaic: phase totals (wall s) decode=" << timing.decode
                            << " (" << pct(timing.decode) << "%) rectify=" << timing.rectify
                            << " (" << pct(timing.rectify) << "%) seam=" << timing.seam << " ("
                            << pct(timing.seam) << "%) mosaic=" << timing.mosaic << " ("
                            << pct(timing.mosaic) << "%) copy=" << timing.copy << " ("
                            << pct(timing.copy) << "%) colour=" << timing.colour << " ("
                            << pct(timing.colour) << "%) fill=" << timing.fill << " ("
                            << pct(timing.fill) << "%) total=" << ortho_seconds
                            << "s; cache " << platform::format_gb(
                                   static_cast<double>(photos.budget_bytes()))
                            << " (" << cache_frames << " frames); decodes=" << photos.misses()
                            << " hits=" << photos.hits() << " over " << cameras.size()
                            << " photos (" << (cameras.empty() ? 0.0
                                                               : static_cast<double>(photos.misses()) /
                                                                     static_cast<double>(cameras.size()))
                            << " per photo)";
    }
    if (use_store) {
        // Persist the manifest and drop the decoded-tile cache; the asset owns
        // the store and its scratch tree from here on.
        output_store->flush();
        result.store = output_store;
        result.store_scratch = output_scratch;
        if (checkpoint) {
            // Done: the folder is the product's own scratch from here on.
            checkpoint->finish();
            std::error_code remove_ec;
            fs::remove(labels_snapshot_file, remove_ec);
            output_scratch->unkeep();
        }
    }
    // Each run APPENDS a new orthomosaic asset and makes it active, so an
    // earlier orthomosaic is never overwritten.
    OrthomosaicAsset& asset = chunk->add_orthomosaic(asset_label);
    *asset.data = std::move(result);
}

}  // namespace alphashape
