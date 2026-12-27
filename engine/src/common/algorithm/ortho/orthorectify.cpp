// True orthorectification: see orthorectify.hpp for the contract.

#include "common/algorithm/ortho/orthorectify.hpp"

#include "common/algorithm/ortho/render_model.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace alphashape::ortho {
namespace {

/// Colour reads that landed outside the camera's image crop since the last
/// reset. Test-only, like the occlusion counter: a correct crop box makes it 0,
/// and a tile store that reads the wrong crop would otherwise be invisible.
/// Declared here (before sample_rgb) because the sampler increments it.
std::atomic<std::uint64_t> g_out_of_crop_reads{0};

/// Bilinear DEM height at the plane-frame point (x, y), nodata-aware: nodata
/// neighbours are dropped and the remaining weights renormalised. Returns
/// `nodata` when nothing valid contributes, or the point is off the grid (the
/// outer half cell is treated as nodata so we do not extrapolate).
double sample_dem(const GeoRaster<float>& dem, float nodata, double x, double y) {
    const RasterGrid& grid = dem.grid;
    const Eigen::Vector2d c = grid.to_pixel(x, y);
    const double cf = c.x() - 0.5;  // integer at a cell centre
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
                continue;  // do not extrapolate past the edge
            }
            const float h = dem.at(col, row);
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

/// The tallest valid DEM sample, the height above which the marching ray can no
/// longer be occluded.
double dem_max(const GeoRaster<float>& dem, float nodata) {
    double best = -std::numeric_limits<double>::infinity();
    for (const float h : dem.data) {
        if (h != nodata && !std::isnan(h)) {
            best = std::max(best, static_cast<double>(h));
        }
    }
    return best;
}

/// The local surface normal of the DEM at plane-frame (x, y), in the plane frame
/// (x east, y north, z up), unit length. The gradient is a central difference
/// over the DEM's own cells, nodata-aware: a missing neighbour falls back to the
/// one-sided difference, and a cell with no valid neighbour at all returns the
/// vertical (0, 0, 1) rather than inventing a slope.
///
/// `metres_per_unit_x/y` scale the plane's x/y axes to ground metres: a
/// Geographic plane carries degrees there while z is metres, so the gradient's
/// denominator must be the cell's GROUND width (`pixel_size * metres_per_unit`),
/// not its degree width, or a flat cell would read as a flying cliff.
///
/// The normal is what the incidence is measured against. A steep DEM cell (a
/// wall, a fake ramp, an extrapolated edge) has a normal far from vertical, so a
/// near-nadir camera hits it at a grazing incidence -- the stretch a
/// view-vs-vertical test alone cannot see.
Eigen::Vector3d surface_normal(const GeoRaster<float>& dem, float nodata, double x, double y,
                              double metres_per_unit_x, double metres_per_unit_y) {
    const RasterGrid& grid = dem.grid;
    const Eigen::Vector2d c = grid.to_pixel(x, y);
    const int col = static_cast<int>(std::floor(c.x()));
    const int row = static_cast<int>(std::floor(c.y()));
    const auto height_at = [&](int cc, int rr, double& out) {
        if (!grid.contains_pixel(cc, rr)) {
            return false;
        }
        const float h = dem.at(cc, rr);
        if (h == nodata || std::isnan(h)) {
            return false;
        }
        out = static_cast<double>(h);
        return true;
    };
    double h_here = 0.0;
    if (!height_at(col, row, h_here)) {
        return Eigen::Vector3d(0.0, 0.0, 1.0);
    }
    // Central difference where both neighbours are valid, one-sided otherwise.
    const auto slope = [&](int dc, int dr, double cell) {
        double a = 0.0;
        double b = 0.0;
        const bool has_a = height_at(col - dc, row - dr, a);
        const bool has_b = height_at(col + dc, row + dr, b);
        if (has_a && has_b) {
            return (b - a) / (2.0 * cell);
        }
        if (has_b) {
            return (b - h_here) / cell;
        }
        if (has_a) {
            return (h_here - a) / cell;
        }
        return 0.0;
    };
    // The cell's ground width: a metric plane has metres_per_unit = 1, a
    // Geographic one carries the arc length per degree.
    const double cell_x = grid.pixel_size_x * (metres_per_unit_x > 0.0 ? metres_per_unit_x : 1.0);
    const double cell_y = grid.pixel_size_y * (metres_per_unit_y > 0.0 ? metres_per_unit_y : 1.0);
    // y grows NORTH but row grows SOUTH, so the row difference is negated.
    const double dz_dx = slope(1, 0, cell_x);
    const double dz_dy = -slope(0, 1, cell_y);
    Eigen::Vector3d n(-dz_dx, -dz_dy, 1.0);
    const double norm = n.norm();
    return norm > 0.0 ? n / norm : Eigen::Vector3d(0.0, 0.0, 1.0);
}

/// True when the DEM cell at plane-frame (x, y) is SUPPORTED: measured, or
/// interpolated inside the measured area, or interpolated in a DEM the user
/// asked to extrapolate. `support` is the DEM's per-cell mask (1 = measured or
/// interpolated inside the measured area, 0 = extrapolated beyond it); an empty
/// mask means every valid cell is supported (an old project, or a source with no
/// fill), so the cell is supported. `allow_unsupported` is set when the DEM was
/// built with interpolation "extrapolated", where the user explicitly asked for
/// the surface to be carried past the last measurement.
bool cell_supported(const std::vector<std::uint8_t>& support, const RasterGrid& grid, double x,
                    double y, bool allow_unsupported) {
    if (allow_unsupported || support.empty()) {
        return true;
    }
    const Eigen::Vector2d c = grid.to_pixel(x, y);
    const int col = static_cast<int>(std::floor(c.x()));
    const int row = static_cast<int>(std::floor(c.y()));
    if (!grid.contains_pixel(col, row)) {
        return false;
    }
    const std::size_t index = static_cast<std::size_t>(row) *
                                  static_cast<std::size_t>(grid.width) +
                              static_cast<std::size_t>(col);
    return index < support.size() && support[index] != 0;
}

/// A shared empty support mask, so a caller that passes an OrthoSupport with no
/// mask (or no OrthoSupport at all) reads "every valid cell supported".
const std::vector<std::uint8_t> kEmptySupport;

/// The camera's FULL-resolution sensor dimensions. The calibration carries them
/// and is authoritative; a camera whose calibration lacks them (width/height 0)
/// falls back to the decoded image's own size times image_scale, which is the
/// same frame. Returns (0, 0) when neither is known.
std::pair<double, double> sensor_dimensions(const OrthoCamera& camera) {
    if (camera.calibration.width > 0 && camera.calibration.height > 0) {
        return {static_cast<double>(camera.calibration.width),
                static_cast<double>(camera.calibration.height)};
    }
    if (camera.image != nullptr && !camera.image->empty()) {
        const double scale = camera.image_scale > 0.0 ? camera.image_scale : 1.0;
        return {static_cast<double>(camera.image->width()) * scale,
                static_cast<double>(camera.image->height()) * scale};
    }
    return {0.0, 0.0};
}

/// Bilinear colour sample of an 8-bit 1- or 3-channel image at continuous pixel
/// coordinates (0.5, 0.5) = centre of the top-left pixel. Edges clamp.
///
/// `scale` is full-resolution pixels per decoded pixel (OrthoCamera::image_scale):
/// the coordinates are in the FULL-resolution sensor frame, so they are divided
/// by it before the read. With the 0.5 = centre convention that division is
/// exact: a full-resolution coordinate u maps to the decoded coordinate u/scale,
/// because decoded pixel j (the mean of full-resolution pixels [j*scale,
/// (j+1)*scale)) has its centre at full-resolution u = (j + 0.5) * scale.
/// `origin_x/y` are the decoded-pixel position of `image`'s top-left pixel
/// inside the whole decoded frame (OrthoCamera::image_origin_x/y): a crop is
/// read at the decoded coordinate minus the origin. A read that lands outside
/// the crop is clamped to the crop's edge, exactly as a read outside the whole
/// image is clamped to the image's edge; a correct crop box never asks for one.
/// `is_crop` says whether `image` is a crop at all, and `frame_w`/`frame_h` are
/// the whole decoded frame's size, so a read the crop clamps but the frame would
/// not (a genuine crop miss) is counted while a read at the frame's own edge is
/// not.
void sample_rgb(const Image& image, double u, double v, double scale, std::uint8_t out[3],
                int origin_x = 0, int origin_y = 0, bool is_crop = false, int frame_w = 0,
                int frame_h = 0) {
    const int w = image.width();
    const int h = image.height();
    const int ch = image.channels();
    const double xc = u / scale - 0.5 - static_cast<double>(origin_x);
    const double yc = v / scale - 0.5 - static_cast<double>(origin_y);
    const int x0 = static_cast<int>(std::floor(xc));
    const int y0 = static_cast<int>(std::floor(yc));
    const double fx = xc - static_cast<double>(x0);
    const double fy = yc - static_cast<double>(y0);
    // A crop read that lands outside the crop is a silent wrong colour (it is
    // clamped to the crop's edge). Count it so a too-small crop box is visible.
    // The bilinear support is the 2x2 block at (x0, y0). A read is a crop MISS
    // only when the crop clamps it to a different pixel than the whole frame
    // would: a read at the frame's own edge (the crop's edge coincides with the
    // frame's) clamps identically either way, so it is not a miss and is not
    // counted. With a correct box (padded past every pixel the block reads) the
    // count is exactly 0.
    if (is_crop && frame_w > 0 && frame_h > 0) {
        const auto clamps_differently = [](int c, int origin, int crop_extent, int frame_extent) {
            const int crop_clamped = std::clamp(c, 0, crop_extent - 1) + origin;
            const int frame_clamped = std::clamp(c + origin, 0, frame_extent - 1);
            return crop_clamped != frame_clamped;
        };
        if (clamps_differently(x0, origin_x, w, frame_w) ||
            clamps_differently(x0 + 1, origin_x, w, frame_w) ||
            clamps_differently(y0, origin_y, h, frame_h) ||
            clamps_differently(y0 + 1, origin_y, h, frame_h)) {
            g_out_of_crop_reads.fetch_add(1, std::memory_order_relaxed);
        }
    }
    for (int c = 0; c < 3; ++c) {
        const int channel = (ch >= 3) ? c : 0;  // grey replicates to RGB
        double acc = 0.0;
        for (int dy = 0; dy <= 1; ++dy) {
            for (int dx = 0; dx <= 1; ++dx) {
                const int sx = std::clamp(x0 + dx, 0, w - 1);
                const int sy = std::clamp(y0 + dy, 0, h - 1);
                const double wgt = (dx == 0 ? 1.0 - fx : fx) * (dy == 0 ? 1.0 - fy : fy);
                acc += wgt * static_cast<double>(image.at(sx, sy, channel));
            }
        }
        out[c] = static_cast<std::uint8_t>(std::lround(std::clamp(acc, 0.0, 255.0)));
    }
}

/// Bilinear read of one band plane at full-resolution sensor coords (u, v),
/// with the same clamp rule sample_rgb uses. `scale` is the decode denominator
/// (the band planes are decoded at the same scale as the display image), and
/// `origin_x`/`origin_y` are the crop origin in decoded pixels. The result is
/// the source DN widened to 16 bits: an 8-bit source is scaled 1:1 (DN 0..255
/// stays 0..255), a 16-bit source is kept exact.
std::uint16_t sample_band(const GeoRaster<float>& plane, double u, double v, double scale,
                          int origin_x, int origin_y) {
    const int w = plane.grid.width;
    const int h = plane.grid.height;
    if (w <= 0 || h <= 0) {
        return 0;
    }
    const double xc = u / scale - 0.5 - static_cast<double>(origin_x);
    const double yc = v / scale - 0.5 - static_cast<double>(origin_y);
    const int x0 = static_cast<int>(std::floor(xc));
    const int y0 = static_cast<int>(std::floor(yc));
    const double fx = xc - static_cast<double>(x0);
    const double fy = yc - static_cast<double>(y0);
    double acc = 0.0;
    for (int dy = 0; dy <= 1; ++dy) {
        for (int dx = 0; dx <= 1; ++dx) {
            const int sx = std::clamp(x0 + dx, 0, w - 1);
            const int sy = std::clamp(y0 + dy, 0, h - 1);
            const double wgt = (dx == 0 ? 1.0 - fx : fx) * (dy == 0 ? 1.0 - fy : fy);
            acc += wgt * static_cast<double>(plane.at(sx, sy));
        }
    }
    const double clamped = std::clamp(acc, 0.0, 65535.0);
    return static_cast<std::uint16_t>(std::lround(clamped));
}

/// Fill `params` from a Calibration in the kCalibrationParamCount order.
void calibration_params(const Calibration& calibration, double params[kCalibrationParamCount]) {
    params[0] = calibration.f;
    params[1] = calibration.cx;
    params[2] = calibration.cy;
    params[3] = calibration.b1;
    params[4] = calibration.b2;
    params[5] = calibration.k1;
    params[6] = calibration.k2;
    params[7] = calibration.k3;
    params[8] = calibration.k4;
    params[9] = calibration.p1;
    params[10] = calibration.p2;
    params[11] = calibration.p3;
    params[12] = calibration.p4;
}

/// True when the surface at `z` blocks the segment P->Q by more than `tol`.
bool blocked(const GeoRaster<float>& dem, float nodata, double tol, double x, double y,
             double z) {
    const double surface = sample_dem(dem, nodata, x, y);
    return surface != static_cast<double>(nodata) && surface > z + tol;
}

/// A safety stop against a pathological (or NaN-driven) loop, NOT a geometric
/// bound. The march's real bound is metric: it stops as soon as the ray climbs
/// above `dem_max + tol`, at which height occlusion is impossible. How far that
/// takes is a property of the scene, not of the output grid, which is what the
/// per-output-cell cost contract relies on (see the comment at the march).
///
/// The previous fixed cap of 4096 samples was an implicit geometry assumption:
/// 4096 half-DEM-cell steps do not always reach the crest of a long slope viewed
/// at a grazing angle, so a genuine occluder could be dropped. The cap is now
/// only what turns "this ray never got above the terrain" into a finite loop.
constexpr std::size_t kMaxOcclusionSamplesPerRay = 1000000;

/// The coarsest pyramid level the skip considers. Level L covers 2^L node
/// columns/rows, so 8 is a 256-cell block: on a 10 cm DEM that is a 25 m square,
/// far larger than any single occluder's shadow, and the level count is capped
/// anyway by the DEM's own size.
constexpr int kMaxOcclusionSkipLevel = 8;

/// The rounding margin the skip requires before it declares a block safe. The
/// renormalised bilinear sample is a convex combination of the valid nodes, so
/// it is <= the four-node max in exact arithmetic; a float max and a double
/// renormalisation can still round a hair above it, so the block is only
/// trusted when `pz + tol` clears the max by this much.
double occlusion_skip_margin(double max_height) {
    return 1e-6 * std::max(1.0, std::abs(max_height));
}

/// The march's skip test: the coarsest level whose block containing node
/// (c0, r0) is safe at height `pz`, or -1 when none is. A safe block means every
/// sample whose floor()-ed node position stays inside it is unblocked, because
/// the ray only rises (the caller only asks when dir.z > 0).
int safe_skip_level(const OcclusionMaxPyramid& pyramid, int c0, int r0, double pz,
                    double tol) {
    const int levels = std::min(pyramid.level_count(), kMaxOcclusionSkipLevel + 1);
    for (int level = levels - 1; level >= 0; --level) {
        const int bc = c0 >> level;
        const int br = r0 >> level;
        if (bc < 0 || br < 0 || bc >= pyramid.level_width(level) ||
            br >= pyramid.level_height(level)) {
            continue;
        }
        const double m = static_cast<double>(pyramid.at(level, bc, br));
        if (!std::isfinite(m)) {
            continue;  // no valid node in the block: nothing to skip over
        }
        if (pz + tol >= m + occlusion_skip_margin(m)) {
            return level;
        }
    }
    return -1;
}

/// The last sample index k' whose position is CERTAINLY inside the level-L block
/// that holds node (c0, r0) at sample k, given the linear pixel-space ray. The
/// block spans node columns [bc*2^L, (bc+1)*2^L) and rows likewise; the ray's
/// node position is (to_pixel(px, py) - 0.5) floored. One step of slack is
/// subtracted so a floating-point difference in to_pixel can never make the
/// caller skip a sample that would have left the block.
///
/// Returns k (the current sample) when the ray leaves the block immediately, so
/// the caller evaluates that sample and continues normally.
std::size_t last_sample_in_block(const RasterGrid& grid, const Eigen::Vector3d& p,
                                 const Eigen::Vector3d& dir, double mx, double my, double step,
                                 std::size_t k, int level, int c0, int r0) {
    const int bc = c0 >> level;
    const int br = r0 >> level;
    // The block's node-coordinate bounds, in the same frame sample_dem floors.
    const double node_lo_c = static_cast<double>(bc << level);
    const double node_hi_c = static_cast<double>((bc + 1) << level);
    const double node_lo_r = static_cast<double>(br << level);
    const double node_hi_r = static_cast<double>((br + 1) << level);
    // Node coordinate = to_pixel(px, py) - 0.5. to_pixel is affine in (px, py),
    // and (px, py) is affine in s, so the node coordinate is affine in s too.
    const Eigen::Vector2d c0_px = grid.to_pixel(p.x(), p.y());
    const Eigen::Vector2d c1_px =
        grid.to_pixel(p.x() + dir.x() * step / mx, p.y() + dir.y() * step / my);
    const double dc = c1_px.x() - c0_px.x();  // node-column change per step
    const double dr = c1_px.y() - c0_px.y();  // node-row change per step
    const double nc = c0_px.x() - 0.5;
    const double nr = c0_px.y() - 0.5;
    // The largest k' >= k with node position still inside the block. Solve the
    // two axes independently and take the tighter bound.
    double k_max = std::numeric_limits<double>::infinity();
    const auto bound_axis = [&](double n, double dn, double lo, double hi) {
        if (dn > 0.0) {
            k_max = std::min(k_max, (hi - n) / dn);
        } else if (dn < 0.0) {
            k_max = std::min(k_max, (lo - n) / dn);
        }
    };
    bound_axis(nc, dc, node_lo_c, node_hi_c);
    bound_axis(nr, dr, node_lo_r, node_hi_r);
    if (!std::isfinite(k_max)) {
        return k;  // the ray does not move in node space: no skip
    }
    // k_max is a real-valued sample index; the last INTEGER sample certainly
    // inside is floor(k_max), minus one step of slack.
    const double k_last = std::floor(k_max) - 1.0;
    if (!(k_last > static_cast<double>(k))) {
        return k;  // leaves the block at once: evaluate this sample
    }
    return static_cast<std::size_t>(k_last);
}

/// The occlusion march shared by orthorectify() and project_surface_point().
/// Returns true when the ray from P toward the camera is blocked. `samples`
/// counts EVALUATED samples (skipped ones are not counted), which is the
/// test-only cost contract. With `occlusion == nullptr` this is the original
/// per-sample march, untouched.
bool march_occluded(const GeoRaster<float>& dem, float nodata, double tol,
                    const Eigen::Vector3d& p, const Eigen::Vector3d& dir, double mx, double my,
                    double step, double march_end, double max_height,
                    const OcclusionMaxPyramid* occlusion, std::size_t& samples) {
    const bool can_skip = occlusion != nullptr && !occlusion->empty() && dir.z() > 0.0 &&
                          occlusion->width == dem.grid.width &&
                          occlusion->height == dem.grid.height;
    const RasterGrid& grid = dem.grid;
    std::size_t k = 0;
    for (double s = step; s <= march_end && k < kMaxOcclusionSamplesPerRay; s += step) {
        ++k;
        const double px = p.x() + dir.x() * s / mx;
        const double py = p.y() + dir.y() * s / my;
        const double pz = p.z() + dir.z() * s;
        if (pz > max_height + tol) {
            break;  // above every surface sample: cannot be occluded
        }
        if (can_skip) {
            // The node position sample_dem would floor, exactly as it computes it.
            const Eigen::Vector2d c = grid.to_pixel(px, py);
            const int c0 = static_cast<int>(std::floor(c.x() - 0.5));
            const int r0 = static_cast<int>(std::floor(c.y() - 0.5));
            const int level = safe_skip_level(*occlusion, c0, r0, pz, tol);
            if (level >= 0) {
                std::size_t k_last = last_sample_in_block(grid, p, dir, mx, my, step, k,
                                                          level, c0, r0);
                // The cap counts skipped samples exactly as if evaluated, so a
                // capped ray stops at the same k.
                if (k_last >= kMaxOcclusionSamplesPerRay) {
                    k_last = kMaxOcclusionSamplesPerRay - 1;
                }
                if (k_last > k) {
                    // Every sample k+1 .. k_last stays in the safe block and the
                    // ray only rises, so none can be blocked. Advance s by the
                    // SAME repeated addition the original loop uses, so the next
                    // evaluated sample's s is bit-identical to the reference.
                    const std::size_t skipped = k_last - k;
                    for (std::size_t j = 0; j < skipped; ++j) {
                        s += step;
                    }
                    k = k_last;
                    continue;
                }
            }
        }
        ++samples;
        if (blocked(dem, nodata, tol, px, py, pz)) {
            return true;
        }
    }
    return false;
}

/// The smallest cosine of the incidence angle (against the local surface normal)
/// a cell may be coloured from. The ground footprint of one image pixel is
/// stretched by 1/cos(incidence) along the steepest direction, so a view with
/// cos(incidence) below 1/kMaxGroundStretch covers more than kMaxGroundStretch
/// times its nadir area in that one image pixel: the rectified colour is a smear
/// of a few photograph pixels spread over many ground cells. This is the
/// "stretched roof with moire" artefact. It is measured against the DEM's local
/// normal, not against vertical, because a near-nadir camera over a steep or
/// wrongly interpolated surface still hits that surface at a grazing incidence:
/// the view being near-vertical says nothing about the stretch when the surface
/// is what is steep.
///
/// kMaxGroundStretch = 4 means an image pixel may cover at most 4x its nadir
/// ground size before the view is rejected for that cell: cos = 1/4 = 0.25, i.e.
/// about 75.5 degrees of incidence. A factor of 1-2 is ordinary foreshortening on
/// a roof or a slope and keeps full texture; by 4x a single photograph pixel
/// spans four or more output cells and the resampled colour can no longer carry
/// detail, only the average -- which is exactly the streak. Cells with no view
/// under the limit are left invalid so the mosaic blend cannot be forced to use
/// a stretched view when it is the only one.
constexpr double kMaxGroundStretch = 4.0;
constexpr double kMinIncidenceCosine = 1.0 / kMaxGroundStretch;

/// Direction-only pre-filter for the incidence test: a view direction `dir`
/// against an upward-facing unit normal (n_z >= 0). For dir.z >= 0 a steep face
/// can always align with the ray, so no rejection is possible. For dir.z < 0
/// the largest incidence any upward normal can give is sqrt(1 - dir.z^2) (a
/// horizontal normal aligned with the horizontal part of dir), so a direction
/// with dir.z^2 > 1 - kMinIncidenceCosine^2 can never pass the test whatever
/// the surface does. Cheap (no DEM read) and exact: it never rejects a
/// candidate the surface-incidence rule would accept.
bool can_reach_min_incidence(double dir_z) {
    return dir_z >= 0.0 ||
           dir_z * dir_z <= 1.0 - kMinIncidenceCosine * kMinIncidenceCosine;
}

/// DEM samples taken by the occlusion march since the last reset. Test-only:
/// the cost contract (samples per output cell must not follow the output grid)
/// is otherwise unobservable from a tile's contents.
std::atomic<std::uint64_t> g_occlusion_samples{0};

}  // namespace

namespace {
std::atomic<bool> g_project_before_march{true};
std::atomic<std::uint64_t> g_diag_cells{0}, g_diag_ground{0}, g_diag_project{0}, g_diag_march{0},
    g_diag_normal{0}, g_diag_colour{0};
std::atomic<std::uint64_t> g_count_cells{0};
std::atomic<std::uint64_t> g_count_no_ground{0};
std::atomic<std::uint64_t> g_count_grazing{0};
std::atomic<std::uint64_t> g_count_off_image{0};
std::atomic<std::uint64_t> g_count_hidden{0};
std::atomic<std::uint64_t> g_count_occluded{0};
std::atomic<std::uint64_t> g_count_stretched{0};
std::atomic<std::uint64_t> g_count_valid{0};
}  // namespace

void set_project_before_march_for_test(bool project_first) {
    g_project_before_march.store(project_first, std::memory_order_relaxed);
}

OrthoCellCounts ortho_cell_counts() {
    OrthoCellCounts out;
    out.cells = g_count_cells.load(std::memory_order_relaxed);
    out.no_ground = g_count_no_ground.load(std::memory_order_relaxed);
    out.grazing = g_count_grazing.load(std::memory_order_relaxed);
    out.off_image = g_count_off_image.load(std::memory_order_relaxed);
    out.hidden = g_count_hidden.load(std::memory_order_relaxed);
    out.occluded = g_count_occluded.load(std::memory_order_relaxed);
    out.stretched = g_count_stretched.load(std::memory_order_relaxed);
    out.valid = g_count_valid.load(std::memory_order_relaxed);
    out.march_samples = occlusion_sample_count();
    out.diag_cells = g_diag_cells.load(std::memory_order_relaxed);
    out.ns_ground = g_diag_ground.load(std::memory_order_relaxed);
    out.ns_project = g_diag_project.load(std::memory_order_relaxed);
    out.ns_march = g_diag_march.load(std::memory_order_relaxed);
    out.ns_normal = g_diag_normal.load(std::memory_order_relaxed);
    out.ns_colour = g_diag_colour.load(std::memory_order_relaxed);
    return out;
}

void reset_ortho_cell_counts() {
    g_count_cells.store(0, std::memory_order_relaxed);
    g_count_no_ground.store(0, std::memory_order_relaxed);
    g_count_grazing.store(0, std::memory_order_relaxed);
    g_count_off_image.store(0, std::memory_order_relaxed);
    g_count_hidden.store(0, std::memory_order_relaxed);
    g_count_occluded.store(0, std::memory_order_relaxed);
    g_count_stretched.store(0, std::memory_order_relaxed);
    g_count_valid.store(0, std::memory_order_relaxed);
    reset_occlusion_sample_count();
}

std::uint64_t occlusion_sample_count() {
    return g_occlusion_samples.load(std::memory_order_relaxed);
}

void reset_occlusion_sample_count() {
    g_occlusion_samples.store(0, std::memory_order_relaxed);
}

std::uint64_t out_of_crop_read_count() {
    return g_out_of_crop_reads.load(std::memory_order_relaxed);
}

void reset_out_of_crop_read_count() {
    g_out_of_crop_reads.store(0, std::memory_order_relaxed);
}

void SurfaceSample::sample_colour(const Image& image, double scale, std::uint8_t out[3]) const {
    sample_rgb(image, u, v, scale, out);
}

OcclusionMaxPyramid build_occlusion_max_pyramid(const GeoRaster<float>& dem, float nodata) {
    OcclusionMaxPyramid pyramid;
    const RasterGrid& grid = dem.grid;
    if (grid.width <= 0 || grid.height <= 0 || dem.empty()) {
        return pyramid;
    }
    pyramid.width = grid.width;
    pyramid.height = grid.height;

    // Level 0: the max of the valid heights among the four nodes around each
    // node position (c0, r0) -- exactly the nodes sample_dem() reads for a query
    // whose floor()-ed position is (c0, r0). -inf where none is valid.
    const float neg_inf = -std::numeric_limits<float>::infinity();
    std::vector<float> level0(static_cast<std::size_t>(grid.width) *
                                  static_cast<std::size_t>(grid.height),
                              neg_inf);
    const auto valid_height = [&](int col, int row, float& out) {
        if (!grid.contains_pixel(col, row)) {
            return false;
        }
        const float h = dem.at(col, row);
        if (h == nodata || std::isnan(h)) {
            return false;
        }
        out = h;
        return true;
    };
    for (int r0 = 0; r0 < grid.height; ++r0) {
        for (int c0 = 0; c0 < grid.width; ++c0) {
            float best = neg_inf;
            for (int dr = 0; dr <= 1; ++dr) {
                for (int dc = 0; dc <= 1; ++dc) {
                    float h = 0.0F;
                    if (valid_height(c0 + dc, r0 + dr, h)) {
                        best = std::max(best, h);
                    }
                }
            }
            level0[static_cast<std::size_t>(r0) * static_cast<std::size_t>(grid.width) +
                   static_cast<std::size_t>(c0)] = best;
        }
    }
    pyramid.level_widths.push_back(grid.width);
    pyramid.level_heights.push_back(grid.height);
    pyramid.levels.push_back(std::move(level0));

    // Level L: the max over the 2x2 children of level L-1. Block (r, c) at level
    // L covers node columns [c*2^L, (c+1)*2^L) and rows likewise.
    while (pyramid.level_widths.back() > 1 || pyramid.level_heights.back() > 1) {
        const int pw = pyramid.level_widths.back();
        const int ph = pyramid.level_heights.back();
        const int w = (pw + 1) / 2;
        const int h = (ph + 1) / 2;
        const std::vector<float>& prev = pyramid.levels.back();
        std::vector<float> next(static_cast<std::size_t>(w) * static_cast<std::size_t>(h),
                                neg_inf);
        for (int r = 0; r < h; ++r) {
            for (int c = 0; c < w; ++c) {
                float best = neg_inf;
                for (int dr = 0; dr <= 1; ++dr) {
                    for (int dc = 0; dc <= 1; ++dc) {
                        const int cc = 2 * c + dc;
                        const int rr = 2 * r + dr;
                        if (cc < pw && rr < ph) {
                            best = std::max(
                                best, prev[static_cast<std::size_t>(rr) *
                                               static_cast<std::size_t>(pw) +
                                           static_cast<std::size_t>(cc)]);
                        }
                    }
                }
                next[static_cast<std::size_t>(r) * static_cast<std::size_t>(w) +
                     static_cast<std::size_t>(c)] = best;
            }
        }
        pyramid.level_widths.push_back(w);
        pyramid.level_heights.push_back(h);
        pyramid.levels.push_back(std::move(next));
    }
    return pyramid;
}

bool project_surface_point(const GeoRaster<float>& dem, float dem_nodata,
                           const OrthoCamera& camera, double occlusion_tolerance,
                           const Eigen::Vector3d& p, const OrthoSurfaceRange& surface_range,
                           SurfaceSample& out, const OcclusionMaxPyramid* occlusion) {
    if (dem.empty()) {
        return false;
    }
    // The pixel is bounded by the FULL-resolution sensor dimensions, which the
    // calibration carries. The decoded photograph may be a reduced
    // (1/image_scale) decode, so its own width()/height() are NOT the sensor
    // size; the geometry must stay in full-resolution coordinates.
    const auto [iw, ih] = sensor_dimensions(camera);
    if (!(iw > 0.0) || !(ih > 0.0)) {
        return false;
    }

    // The occlusion march runs in the plane frame, exactly as orthorectify()
    // does: the direction is metric when the plane is geographic, and the centre
    // is the plane-frame optical centre.
    const Eigen::Vector3d centre =
        camera.plane_to_local && camera.plane_centre.has_value() ? *camera.plane_centre
                                                                 : camera.centre();
    const double mx = camera.plane_metres_per_unit.x();
    const double my = camera.plane_metres_per_unit.y();
    const bool metric_march = mx != 1.0 || my != 1.0;
    const double step =
        0.5 * std::max(dem.grid.pixel_size_x, dem.grid.pixel_size_y) *
        (metric_march ? std::max(mx, my) : 1.0);
    const double max_height = surface_range.highest;

    const Eigen::Vector3d to_cam =
        metric_march ? Eigen::Vector3d((centre.x() - p.x()) * mx, (centre.y() - p.y()) * my,
                                       centre.z() - p.z())
                     : centre - p;
    const double distance = to_cam.norm();
    if (!(distance > 0.0)) {
        return false;
    }
    const Eigen::Vector3d dir = to_cam / distance;
    if (!can_reach_min_incidence(dir.z())) {
        return false;  // cannot reach the incidence limit for any upward normal
    }

    double march_end = distance;
    if (dir.z() > 0.0 && std::isfinite(max_height)) {
        const double rise = (max_height + occlusion_tolerance) - p.z();
        if (rise <= 0.0) {
            march_end = 0.0;  // already above every sample: no occluder
        } else {
            march_end = std::min(march_end, rise / dir.z());
        }
    }
    std::size_t samples = 0;
    if (march_occluded(dem, dem_nodata, occlusion_tolerance, p, dir, mx, my, step, march_end,
                       max_height, occlusion, samples)) {
        return false;
    }

    // -- project ---------------------------------------------------------------
    const Eigen::Vector3d posed = camera.plane_to_local ? camera.plane_to_local(p) : p;
    const Eigen::Vector3d p_cam = camera.R * posed + camera.t;
    double params[kCalibrationParamCount];
    calibration_params(camera.calibration, params);
    double pixel[2] = {0.0, 0.0};
    const double p_cam_arr[3] = {p_cam.x(), p_cam.y(), p_cam.z()};
    if (!try_project_point(camera.calibration.type, camera.calibration.width,
                           camera.calibration.height, params, p_cam_arr, pixel)) {
        return false;
    }
    const double u = pixel[0];
    const double v = pixel[1];
    if (!(u >= 0.0 && u <= iw && v >= 0.0 && v <= ih)) {
        return false;
    }
    // The same score orthorectify() assigns this pixel: cos(view vs vertical)
    // times the border taper (whose span is 10% of the short image side).
    const double taper_span = 0.1 * std::min(iw, ih);
    const double edge = std::min(std::min(u, iw - u), std::min(v, ih - v));
    const double taper = std::clamp(edge / taper_span, 0.0, 1.0);
    const double cos_view = std::clamp(dir.z(), 0.0, 1.0);
    // The same stretch rejection orthorectify() applies: the view is admitted
    // by its INCIDENCE against the local DEM normal, so a surface facing an
    // oblique camera still measures colour while an edge-on look at it does
    // not. A view-vs-vertical floor would reject steep ground the rectifier
    // admits. The direction-only bound above is the cheap pre-filter before
    // this DEM normal read.
    const Eigen::Vector3d normal = surface_normal(dem, dem_nodata, p.x(), p.y(), mx, my);
    if (!(dir.dot(normal) >= kMinIncidenceCosine)) {
        return false;
    }
    out.u = u;
    out.v = v;
    out.score = std::max(1e-6, cos_view * taper);
    return true;
}

TileBounds camera_footprint_bounds(
    const RasterGrid& out_grid, const OrthoCamera& camera, double lowest_height,
    double highest_height, int margin_cells) {
    TileBounds full;
    full.x0 = 0;
    full.y0 = 0;
    full.width = out_grid.width;
    full.height = out_grid.height;
    // The sensor geometry is the FULL-resolution frame, taken from the
    // calibration (or the decoded image times image_scale when the calibration
    // lacks it). The decoded photograph may be a reduced decode (image_scale >
    // 1), so its own width()/height() are not the sensor size; the footprint
    // must be bounded in full-resolution coordinates.
    const auto [image_width_d, image_height_d] = sensor_dimensions(camera);
    const int image_width = static_cast<int>(std::lround(image_width_d));
    const int image_height = static_cast<int>(std::lround(image_height_d));
    if (image_width <= 0 || image_height <= 0 || out_grid.width <= 0 ||
        out_grid.height <= 0 || !(highest_height >= lowest_height)) {
        return full;
    }
    // The bounds are computed in the frame the pose acts in. When that is the
    // chunk-local frame (plane_to_local is set) the result has to be carried
    // back onto the plane grid; without the inverse there is no safe box.
    if (camera.plane_to_local && !camera.local_to_plane) {
        return full;
    }
    // The cone-bound argument below needs both heights finite; a DEM with a NaN
    // range is not something to crop against.
    if (!std::isfinite(lowest_height) || !std::isfinite(highest_height)) {
        return full;
    }

    const Eigen::Vector3d centre = camera.centre();
    // The farthest any on-grid ground point can be from the optical centre: the
    // largest corner distance from the camera's own position on the grid, plus
    // the vertical relief. Clipping each border ray there keeps a near-horizontal
    // border ray (a wide-angle or fisheye edge) from producing an unbounded
    // intersection without losing anything that could be on the grid.
    const Eigen::Vector3d centre_plane =
        camera.local_to_plane ? camera.local_to_plane(centre) : centre;
    const double east = out_grid.origin_x +
                        static_cast<double>(out_grid.width) * out_grid.pixel_size_x;
    const double south =
        out_grid.origin_y - static_cast<double>(out_grid.height) * out_grid.pixel_size_y;
    double reach = std::abs(centre.z() - lowest_height) + 1.0;
    for (const double x : {out_grid.origin_x, east}) {
        for (const double y : {out_grid.origin_y, south}) {
            reach = std::max(reach, std::hypot(x - centre_plane.x(), y - centre_plane.y()));
        }
    }
    reach += std::abs(centre.z() - highest_height) + 1.0;

    const TileBounds none;  // zero size: nothing accumulated yet
    double min_x = std::numeric_limits<double>::infinity();
    double max_x = -std::numeric_limits<double>::infinity();
    double min_y = min_x;
    double max_y = max_x;
    bool any = false;

    // The image border, 5 samples per edge: lens distortion bows the border away
    // from the straight pinhole edge, and the intermediate samples bracket it.
    constexpr int kSamplesPerEdge = 5;  // 0, 1/4, 1/2, 3/4, 1 of each edge
    const double iw = static_cast<double>(image_width);
    const double ih = static_cast<double>(image_height);
    auto accumulate = [&](const Eigen::Vector3d& local) {
        const Eigen::Vector3d plane =
            camera.local_to_plane ? camera.local_to_plane(local) : local;
        if (!std::isfinite(plane.x()) || !std::isfinite(plane.y())) {
            return;
        }
        min_x = std::min(min_x, plane.x());
        max_x = std::max(max_x, plane.x());
        min_y = std::min(min_y, plane.y());
        max_y = std::max(max_y, plane.y());
        any = true;
    };
    for (int edge = 0; edge < 4; ++edge) {
        for (int k = 0; k < kSamplesPerEdge; ++k) {
            const double f = static_cast<double>(k) / static_cast<double>(kSamplesPerEdge - 1);
            double u = 0.0;
            double v = 0.0;
            switch (edge) {
                case 0:  // top
                    u = f * iw;
                    v = 0.0;
                    break;
                case 1:  // right
                    u = iw;
                    v = f * ih;
                    break;
                case 2:  // bottom
                    u = f * iw;
                    v = ih;
                    break;
                default:  // left
                    u = 0.0;
                    v = f * ih;
                    break;
            }
            // unproject() never throws: a degenerate calibration returns a
            // straight-ahead ray, and a pixel that cannot be inverted would only
            // make the box smaller, so treat a non-finite ray as "no bound".
            const Eigen::Vector3d d_cam = camera.calibration.unproject(Eigen::Vector2d(u, v));
            if (!d_cam.allFinite()) {
                return full;
            }
            const Eigen::Vector3d direction = camera.R.transpose() * d_cam;
            if (!(std::abs(direction.z()) > 1e-6)) {
                continue;  // parallel to the ground: no bounded intersection
            }
            // Where the ray crosses the lowest and the highest ground height.
            const double t_lo = (lowest_height - centre.z()) / direction.z();
            const double t_hi = (highest_height - centre.z()) / direction.z();
            double s0 = std::min(t_lo, t_hi);
            double s1 = std::max(t_lo, t_hi);
            s0 = std::max(s0, 0.0);
            s1 = std::min(s1, reach);
            if (!(s1 >= s0)) {
                continue;  // the slab is not on the visible side of the camera
            }
            accumulate(centre + s0 * direction);
            accumulate(centre + s1 * direction);
        }
    }
    if (!any) {
        return full;  // nothing boundable: keep the conservative full grid
    }

    const int margin = std::max(0, margin_cells);
    // Distortion bows the true image border away from the polyline through the
    // sampled border points. Inflating the box by 1% of its own extent absorbs
    // any realistic bow (a ~5% distortion moves the border by a few percent of
    // the footprint at most), on top of the fixed cell slack below.
    const double span_x = max_x - min_x;
    const double span_y = max_y - min_y;
    min_x -= 0.01 * span_x;
    max_x += 0.01 * span_x;
    min_y -= 0.01 * span_y;
    max_y += 0.01 * span_y;

    const double px = out_grid.pixel_size_x;
    const double py = out_grid.pixel_size_y;
    // Cell centre i sits at origin + (i + 0.5) * pixel. Floor/ceil with a one
    // cell slack on each side turns the point box into a cell box.
    const int col_lo = static_cast<int>(std::floor((min_x - out_grid.origin_x) / px)) - 1 -
                       margin;
    const int col_hi = static_cast<int>(std::ceil((max_x - out_grid.origin_x) / px)) + 1 + margin;
    const int row_lo = static_cast<int>(std::floor((out_grid.origin_y - max_y) / py)) - 1 - margin;
    const int row_hi = static_cast<int>(std::ceil((out_grid.origin_y - min_y) / py)) + 1 + margin;

    TileBounds bounds;
    bounds.x0 = std::max(0, col_lo);
    bounds.y0 = std::max(0, row_lo);
    const int x1 = std::min(out_grid.width, col_hi + 1);
    const int y1 = std::min(out_grid.height, row_hi + 1);
    bounds.width = std::max(0, x1 - bounds.x0);
    bounds.height = std::max(0, y1 - bounds.y0);
    if (bounds.width <= 0 || bounds.height <= 0) {
        return none;  // the footprint misses the grid entirely
    }
    return bounds;
}

ImageCropBox camera_image_crop_box(const RasterGrid& out_grid, const OrthoCamera& camera,
                                   int decoded_width, int decoded_height, double lowest_height,
                                   double highest_height, int samples, int pad_pixels) {
    ImageCropBox box;
    if (decoded_width <= 0 || decoded_height <= 0 || out_grid.width <= 0 ||
        out_grid.height <= 0 || samples < 2) {
        return box;
    }
    const auto [iw, ih] = sensor_dimensions(camera);
    if (!(iw > 0.0) || !(ih > 0.0)) {
        return box;
    }
    const double scale = camera.image_scale > 0.0 ? camera.image_scale : 1.0;
    double params[kCalibrationParamCount];
    calibration_params(camera.calibration, params);

    // The window's ground footprint, sampled on a grid at both heights. The
    // projection is the rectifier's own: plane_to_local, then the pose, then the
    // calibration's forward model. A point that fails to project (behind the
    // camera, or the model undefined) is skipped; if NOTHING projects the box is
    // empty and the caller falls back to the whole frame.
    //
    // `lowest_height`/`highest_height` are PLANE heights (the same frame as the
    // grid's x/y). Each ground point is built in the plane frame and mapped
    // through plane_to_local here, exactly as the rectifier maps the cell it is
    // about to read, so the projection matches the rectifier's own.
    double min_u = std::numeric_limits<double>::infinity();
    double max_u = -std::numeric_limits<double>::infinity();
    double min_v = min_u;
    double max_v = max_u;
    bool any = false;
    const double east = out_grid.origin_x +
                        static_cast<double>(out_grid.width) * out_grid.pixel_size_x;
    const double south = out_grid.origin_y -
                         static_cast<double>(out_grid.height) * out_grid.pixel_size_y;
    for (int j = 0; j < samples; ++j) {
        const double fy = static_cast<double>(j) / static_cast<double>(samples - 1);
        const double y = out_grid.origin_y + (south - out_grid.origin_y) * fy;
        for (int i = 0; i < samples; ++i) {
            const double fx = static_cast<double>(i) / static_cast<double>(samples - 1);
            const double x = out_grid.origin_x + (east - out_grid.origin_x) * fx;
            for (const double z : {lowest_height, highest_height}) {
                if (!std::isfinite(z)) {
                    continue;
                }
                const Eigen::Vector3d P(x, y, z);
                const Eigen::Vector3d posed = camera.plane_to_local ? camera.plane_to_local(P) : P;
                const Eigen::Vector3d p_cam = camera.R * posed + camera.t;
                double pixel[2] = {0.0, 0.0};
                const double p_cam_arr[3] = {p_cam.x(), p_cam.y(), p_cam.z()};
                if (!try_project_point(camera.calibration.type, camera.calibration.width,
                                       camera.calibration.height, params, p_cam_arr, pixel)) {
                    continue;
                }
                if (!std::isfinite(pixel[0]) || !std::isfinite(pixel[1])) {
                    continue;
                }
                min_u = std::min(min_u, pixel[0]);
                max_u = std::max(max_u, pixel[0]);
                min_v = std::min(min_v, pixel[1]);
                max_v = std::max(max_v, pixel[1]);
                any = true;
            }
        }
    }
    if (!any) {
        return box;
    }
    // Full-resolution pixel coordinates -> decoded pixels, then pad. The pad
    // covers the bilinear support (one decoded pixel each side) plus the caller's
    // safety margin, so a pixel the rectifier reads is inside the box.
    const double pad = static_cast<double>(std::max(0, pad_pixels));
    const double dx0 = min_u / scale - pad;
    const double dy0 = min_v / scale - pad;
    const double dx1 = max_u / scale + pad;
    const double dy1 = max_v / scale + pad;
    box.x0 = std::clamp(static_cast<int>(std::floor(dx0)), 0, decoded_width);
    box.y0 = std::clamp(static_cast<int>(std::floor(dy0)), 0, decoded_height);
    box.x1 = std::clamp(static_cast<int>(std::ceil(dx1)), 0, decoded_width);
    box.y1 = std::clamp(static_cast<int>(std::ceil(dy1)), 0, decoded_height);
    return box;
}

OrthoTile orthorectify(const GeoRaster<float>& dem, float dem_nodata,
                       const RasterGrid& out_grid, const OrthoCamera& camera,
                       int camera_index, double occlusion_tolerance, bool crop,
                       const OrthoSurfaceRange* surface_range,
                       const OrthoCellLattice* lattice, const OrthoSupport* support,
                       const OcclusionMaxPyramid* occlusion) {
    OrthoTile tile;
    tile.camera = camera_index;
    if (camera.image == nullptr || camera.image->empty() || dem.empty()) {
        return tile;  // empty: no buffers, covers nothing
    }

    // The tile buffer. Cropped, this is the camera's footprint only; otherwise it
    // is the full grid, which is exactly the same data with the uncovered border
    // made explicit.
    if (crop) {
        // The surface's own height range. A caller rectifying many cameras (or
        // many blocks) passes it in so the whole DEM is scanned once instead of
        // once per camera; on its own the routine measures it here.
        double lowest = std::numeric_limits<double>::infinity();
        double highest = -std::numeric_limits<double>::infinity();
        if (surface_range != nullptr) {
            lowest = surface_range->lowest;
            highest = surface_range->highest;
        } else {
            for (const float h : dem.data) {
                if (h == dem_nodata || std::isnan(h)) {
                    continue;
                }
                lowest = std::min(lowest, static_cast<double>(h));
                highest = std::max(highest, static_cast<double>(h));
            }
        }
        // The pose acts in the chunk-local frame, so clip the rays against the
        // LOCAL height range. The DEM carries plane heights; when a plane->local
        // map is in force the vertical offset is near-constant over the grid, so
        // carrying the two extremes through the map at the grid centre is enough
        // (the exact per-point map is what the rectifier applies afterwards).
        double local_low = lowest;
        double local_high = highest;
        if (camera.plane_to_local && std::isfinite(lowest) && std::isfinite(highest)) {
            const Eigen::Vector2d mid = out_grid.pixel_center(out_grid.width / 2,
                                                              out_grid.height / 2);
            const Eigen::Vector3d lo = camera.plane_to_local(Eigen::Vector3d(mid.x(), mid.y(), lowest));
            const Eigen::Vector3d hi = camera.plane_to_local(Eigen::Vector3d(mid.x(), mid.y(), highest));
            local_low = std::min(lo.z(), hi.z());
            local_high = std::max(lo.z(), hi.z());
        }
        const TileBounds bounds =
            camera_footprint_bounds(out_grid, camera, local_low, local_high, 2);
        tile.x0 = bounds.x0;
        tile.y0 = bounds.y0;
        tile.width = bounds.width;
        tile.height = bounds.height;
    } else {
        tile.width = out_grid.width;
        tile.height = out_grid.height;
    }
    if (tile.empty()) {
        return tile;
    }
    const std::size_t cells =
        static_cast<std::size_t>(tile.width) * static_cast<std::size_t>(tile.height);
    tile.rgb.assign(cells * 3, 0);
    tile.valid.assign(cells, 0);
    tile.score.assign(cells, 0.0F);
    // Opt-in multiband: one plane per band, same cell order as the display
    // tile. Empty (and never allocated) for the historical single-image path.
    const int band_count = camera.bands != nullptr ? camera.bands->bands : 0;
    if (band_count > 0) {
        tile.bands.assign(static_cast<std::size_t>(band_count),
                          std::vector<std::uint16_t>(cells, 0));
    }

    double params[kCalibrationParamCount];
    calibration_params(camera.calibration, params);
    const Image& image = *camera.image;
    // The sensor frame is the FULL-resolution size; the decoded image may be a
    // reduced decode (image_scale > 1), so its own dimensions are not the sensor
    // size. Every geometric test below uses iw/ih. Plain doubles, not a
    // structured binding: the OpenMP loop below captures them, and Clang does
    // not yet allow capturing a structured binding.
    const std::pair<double, double> sensor = sensor_dimensions(camera);
    const double iw = sensor.first;
    const double ih = sensor.second;
    const double max_height =
        surface_range != nullptr ? surface_range->highest : dem_max(dem, dem_nodata);

    // The occlusion march compares against DEM heights, so it must run in the
    // plane frame. When the pose lives in the chunk-local frame, the caller
    // supplies the centre already mapped into the plane frame; without a
    // plane_to_local map the pose itself is the plane-frame pose.
    const Eigen::Vector3d centre =
        camera.plane_to_local && camera.plane_centre.has_value() ? *camera.plane_centre
                                                                 : camera.centre();

    // The march step is the DEM cell, NOT the output cell: sampling the height
    // field finer than its own resolution cannot reveal an occluder that a
    // half-DEM-cell step would miss, so a user asking for an ortho finer than
    // the DEM (the normal case) does not pay for a march proportional to the
    // ortho cell. Taking the max with the output cell here used to make a
    // 4x-finer ortho walk 4x more samples per output cell, i.e. 16x the work
    // per unit area.
    //
    // When the plane frame is a Geographic one its x/y are degrees while the
    // DEM heights are metres; the march direction and the step are then built
    // in metres (mx, my scale the horizontal axes) so the ray stays a straight
    // line in real space and the step means the same thing on both.
    const double mx = camera.plane_metres_per_unit.x();
    const double my = camera.plane_metres_per_unit.y();
    const bool metric_march = mx != 1.0 || my != 1.0;
    const double step =
        0.5 * std::max(dem.grid.pixel_size_x, dem.grid.pixel_size_y) *
        (metric_march ? std::max(mx, my) : 1.0);
    const double min_dim = std::min(iw, ih);
    const double taper_span = 0.1 * min_dim;
    const double epsilon = 1e-6;

    // Rows and columns of the TILE, which index output cells x0 + col, y0 + row.
    const int width = tile.width;
    const int height = tile.height;
    const int col_start = tile.x0;
    const int row_start = tile.y0;

    // Cells are independent and each writes only its own slot, so the result
    // is bit-identical for any thread count. The inner work (a DEM sample, an
    // occlusion march, a projection and a bilinear image read) dominates the
    // stage, and a full ortho rectifies every camera over the same grid.
    const bool project_first = g_project_before_march.load(std::memory_order_relaxed);
    // The projection and visibility tests of one ground point: 0 = the camera sees
    // it (u, v and the camera-frame depth are filled), 1 = it falls outside the
    // photograph, 2 = the mesh hides it.
    const auto project_cell = [&](const Eigen::Vector3d& P, double& u, double& v,
                                  double& depth) -> int {
        // The pose (R, t) is chunk-local when a plane_to_local map is in force:
        // map the ground point first. With no map this is the historical
        // plane-frame path untouched.
        const Eigen::Vector3d posed = camera.plane_to_local ? camera.plane_to_local(P) : P;
        const Eigen::Vector3d p_cam = camera.R * posed + camera.t;
        double pixel[2] = {0.0, 0.0};
        const double p_cam_arr[3] = {p_cam.x(), p_cam.y(), p_cam.z()};
        if (!try_project_point(camera.calibration.type, camera.calibration.width,
                               camera.calibration.height, params, p_cam_arr, pixel)) {
            return 1;
        }
        u = pixel[0];
        v = pixel[1];
        if (!(u >= 0.0 && u <= iw && v >= 0.0 && v <= ih)) {  // inside the image
            return 1;
        }
        depth = p_cam.z();
        // Mesh visibility (opt-in): the chunk's mesh may hide the point where the
        // DEM does not (a wall or overhang the height field lacks).
        if (camera.mesh_depth != nullptr &&
            camera.mesh_depth->occludes(u, v, depth, camera.mesh_depth_tolerance)) {
            return 2;
        }
        return 0;
    };
    std::uint64_t march_samples = 0;  // test-only cost accounting (see the header)
    std::uint64_t n_no_ground = 0;
    std::uint64_t n_grazing = 0;
    std::uint64_t n_off_image = 0;
    std::uint64_t n_hidden = 0;
    std::uint64_t n_occluded = 0;
    std::uint64_t n_stretched = 0;
    std::uint64_t n_valid = 0;
    std::uint64_t ns_ground = 0, ns_project = 0, ns_march = 0, ns_normal = 0, ns_colour = 0;
    std::uint64_t diag_cells = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+ : march_samples, n_no_ground, n_grazing, n_off_image, n_hidden, n_occluded, n_stretched, n_valid, ns_ground, ns_project, ns_march, ns_normal, ns_colour, diag_cells)
#endif
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            // The cell centre. On a window, evaluate it on the PARENT lattice:
            // the window's own origin differs from the parent's by up to one ulp,
            // which over millions of cells flips a few bilinear samples.
            const bool diag_timed = ((row * 31 + col) & 63) == 0;
            std::chrono::steady_clock::time_point diag_last;
            if (diag_timed) {
                diag_last = std::chrono::steady_clock::now();
                ++diag_cells;
            }
#define DIAG_LAP(bucket)                                                                  \
    if (diag_timed) {                                                                     \
        const auto diag_now = std::chrono::steady_clock::now();                           \
        bucket += static_cast<std::uint64_t>(                                             \
            std::chrono::duration_cast<std::chrono::nanoseconds>(diag_now - diag_last)    \
                .count());                                                                \
        diag_last = diag_now;                                                             \
    }
            const Eigen::Vector2d centre_xy =
                lattice != nullptr
                    ? Eigen::Vector2d(
                          lattice->origin_x +
                              (static_cast<double>(lattice->col_offset + col_start + col) + 0.5) *
                                  out_grid.pixel_size_x,
                          lattice->origin_y -
                              (static_cast<double>(lattice->row_offset + row_start + row) + 0.5) *
                                  out_grid.pixel_size_y)
                    : out_grid.pixel_center(col_start + col, row_start + row);
            const double x = centre_xy.x();
            const double y = centre_xy.y();
            const double z = sample_dem(dem, dem_nodata, x, y);
            if (z == static_cast<double>(dem_nodata)) {
                ++n_no_ground;
                DIAG_LAP(ns_ground);
                continue;  // no ground here
            }
            // Support gate: a cell the DEM extrapolated beyond the measured area
            // is not a measurement, so it is not rectified onto (unless the DEM
            // was built with extrapolation enabled). A hole interpolated inside
            // the measured area is supported and rectified onto normally. This
            // is what keeps the ortho off the invented marginal surface at the
            // block edge.
            if (support != nullptr &&
                !cell_supported(support->mask != nullptr ? *support->mask : kEmptySupport,
                                dem.grid, x, y, support->allow_unsupported)) {
                ++n_no_ground;
                DIAG_LAP(ns_ground);
                continue;
            }
            const Eigen::Vector3d P(x, y, z);
            // Compute the ray in metres when the plane is geographic: the x/y
            // components of `to_cam` and `to_local` (below) are degrees there.
            const Eigen::Vector3d to_cam =
                metric_march ? Eigen::Vector3d((centre.x() - x) * mx, (centre.y() - y) * my,
                                               centre.z() - z)
                             : centre - P;
            const double distance = to_cam.norm();
            if (distance <= 0.0) {
                ++n_no_ground;
                DIAG_LAP(ns_ground);
                continue;
            }
            const Eigen::Vector3d dir = to_cam / distance;
            if (!can_reach_min_incidence(dir.z())) {
                ++n_grazing;
                DIAG_LAP(ns_ground);
                continue;  // clearly grazing: cannot pass the incidence rule
            }

            DIAG_LAP(ns_ground);
            // -- project -----------------------------------------------------
            // The tests of a cell are independent conditions: it is coloured only
            // when every one of them holds, so their ORDER does not change which
            // cells are coloured or how. The cheap ones run first and the
            // occlusion march, which costs far more than a projection, runs last,
            // only for a cell the photograph actually covers: a tile is the
            // bounding box of the camera's footprint, so many of its cells lie
            // outside the frame and used to pay for a march that was then thrown
            // away. (`project_first` false restores the old order, for the test
            // that checks the two agree.)
            double u = 0.0;
            double v = 0.0;
            double p_cam_z = 0.0;
            if (project_first) {
                const int verdict = project_cell(P, u, v, p_cam_z);
                if (verdict == 1) {
                    ++n_off_image;
                    DIAG_LAP(ns_project);
                    continue;
                }
                if (verdict == 2) {
                    ++n_hidden;
                    DIAG_LAP(ns_project);
                    continue;
                }
            }

            DIAG_LAP(ns_project);
            // -- occlusion: march from P toward the camera centre -----------
            // The stop is METRIC and exact: a ray can only be blocked while it
            // is at or below the tallest DEM sample, so it terminates at the
            // point where its height reaches `max_height + tolerance`
            // (pz = P.z + dir.z * s, solved for s). That bound comes from the
            // DEM's own statistics, so it is a property of the scene and not of
            // the output grid -- the per-output-cell cost stays constant however
            // fine the ortho is. When the ray is not climbing (dir.z <= 0) or
            // the DEM has no valid sample, the ray end at `distance` is the only
            // bound. kMaxOcclusionSamplesPerRay is then purely a guard against a
            // NaN-driven loop that never advances.
            double march_end = distance;
            if (dir.z() > 0.0 && std::isfinite(max_height)) {
                const double rise =
                    (max_height + occlusion_tolerance) - P.z();
                if (rise <= 0.0) {
                    march_end = 0.0;  // already above every sample: no occluder
                } else {
                    march_end = std::min(march_end, rise / dir.z());
                }
            }
            std::size_t samples = 0;
            const bool occluded = march_occluded(dem, dem_nodata, occlusion_tolerance, P, dir,
                                                 mx, my, step, march_end, max_height, occlusion,
                                                 samples);
            march_samples += samples;
            if (occluded) {
                ++n_occluded;
                DIAG_LAP(ns_march);
                continue;
            }
            DIAG_LAP(ns_march);
            if (!project_first) {
                const int verdict = project_cell(P, u, v, p_cam_z);
                if (verdict == 1) {
                    ++n_off_image;
                    DIAG_LAP(ns_project);
                    continue;
                }
                if (verdict == 2) {
                    ++n_hidden;
                    DIAG_LAP(ns_project);
                    continue;
                }
            }

            // -- score: cos(view vs vertical) * border taper ----------------
            const double cos_view = std::clamp(dir.z(), 0.0, 1.0);  // plane-frame vertical
            // A grazing view is not a measurement of the surface colour. The
            // stretch is the INCIDENCE against the local DEM normal: a near-nadir
            // camera over a steep or wrongly interpolated surface hits it at a
            // grazing incidence and is rejected, while a genuinely grazing ray
            // over flat ground is rejected too. A view whose footprint is
            // stretched by more than kMaxGroundStretch is not used for this cell;
            // with no better view the cell stays invalid. A separate
            // view-vs-vertical floor is not applied: it also rejects cells on
            // steep ground that a camera faces squarely, whose footprint is not
            // stretched at all.
            const Eigen::Vector3d normal = surface_normal(dem, dem_nodata, x, y, mx, my);
            const double cos_incidence = dir.dot(normal);
            if (!(cos_incidence >= kMinIncidenceCosine)) {
                ++n_stretched;
                DIAG_LAP(ns_normal);
                continue;
            }
            DIAG_LAP(ns_normal);
            const double edge = std::min(std::min(u, iw - u), std::min(v, ih - v));
            const double taper = std::clamp(edge / taper_span, 0.0, 1.0);
            const double score = std::max(epsilon, cos_view * taper);

            // -- colour -----------------------------------------------------
            std::uint8_t rgb[3];
            sample_rgb(image, u, v, camera.image_scale, rgb, camera.image_origin_x,
                       camera.image_origin_y, camera.image_is_crop, camera.image_frame_width,
                       camera.image_frame_height);
            const std::size_t cell =
                static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
                static_cast<std::size_t>(col);
            tile.rgb[cell * 3 + 0] = rgb[0];
            tile.rgb[cell * 3 + 1] = rgb[1];
            tile.rgb[cell * 3 + 2] = rgb[2];
            tile.valid[cell] = 1;
            ++n_valid;
            DIAG_LAP(ns_colour);
            tile.score[cell] = static_cast<float>(score);
            // Opt-in multiband: sample every band at the SAME (u, v) the
            // display colour was read at, so the band planes share this cell's
            // geometry and validity exactly. The band planes are the
            // FULL-resolution source (a multiband TIFF is never decoded scaled
            // or cropped), so they are read at scale 1 with no crop origin; the
            // (u, v) are already in full-resolution sensor coordinates.
            if (band_count > 0) {
                for (int b = 0; b < band_count; ++b) {
                    tile.bands[static_cast<std::size_t>(b)][cell] = sample_band(
                        camera.bands->planes[static_cast<std::size_t>(b)], u, v, 1.0, 0, 0);
                }
            }
        }
    }
    // One atomic per tile, not per cell: the counter is test-only, but the
    // rectifier is on the task's hot path and must not pay for it.
    g_occlusion_samples.fetch_add(march_samples, std::memory_order_relaxed);
    g_diag_cells.fetch_add(diag_cells, std::memory_order_relaxed);
    g_diag_ground.fetch_add(ns_ground, std::memory_order_relaxed);
    g_diag_project.fetch_add(ns_project, std::memory_order_relaxed);
    g_diag_march.fetch_add(ns_march, std::memory_order_relaxed);
    g_diag_normal.fetch_add(ns_normal, std::memory_order_relaxed);
    g_diag_colour.fetch_add(ns_colour, std::memory_order_relaxed);
    g_count_cells.fetch_add(cells, std::memory_order_relaxed);
    g_count_no_ground.fetch_add(n_no_ground, std::memory_order_relaxed);
    g_count_grazing.fetch_add(n_grazing, std::memory_order_relaxed);
    g_count_off_image.fetch_add(n_off_image, std::memory_order_relaxed);
    g_count_hidden.fetch_add(n_hidden, std::memory_order_relaxed);
    g_count_occluded.fetch_add(n_occluded, std::memory_order_relaxed);
    g_count_stretched.fetch_add(n_stretched, std::memory_order_relaxed);
    g_count_valid.fetch_add(n_valid, std::memory_order_relaxed);
    return tile;
}

}  // namespace alphashape::ortho
