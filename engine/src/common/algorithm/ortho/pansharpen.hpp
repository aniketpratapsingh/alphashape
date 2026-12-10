#pragma once

// Pansharpening: fuse a high-resolution panchromatic band with a lower
// resolution multispectral stack, and measure the result.
//
// The functions here are pure: they take float planes on a north-up
// RasterGrid and return float planes on the same grid. Reading a GeoTIFF,
// resolving the chunk's orthomosaic and writing the product live in the task
// adapter (pansharpen_task.hpp).
//
// METHODS
//
//   brovey        MS_i' = MS_i * PAN / I, with I the (equal-weight) mean of the
//                 multispectral bands. Fast and sharp; it assumes the pan band
//                 is the same weighted mean of the true high-resolution bands.
//   gram_schmidt  Laben-Brower style. A simulated low-resolution pan is the
//                 blurred mean of the multispectral bands; the pan is
//                 histogram-matched to it; the multispectral bands are
//                 Gram-Schmidt orthogonalised; the first component is replaced
//                 by the matched pan; the inverse transform is applied; and a
//                 final per-band mean/standard-deviation match restores the
//                 original radiometry. The last step is what keeps the spectral
//                 distortion low.
//   pca           The first principal component of the multispectral stack is
//                 replaced by the mean/standard-deviation-matched pan and the
//                 stack is reconstructed.
//
// CO-ALIGNMENT
//
// A phase-correlation shift between the pan band and the multispectral
// intensity (the mean of the upsampled bands) is estimated on a downsampled
// window and applied to every multispectral band before fusion. The shift is
// subpixel: the correlation peak is refined by a parabola through its three
// neighbours.
//
// QUALITY
//
// The QNR (quality with no reference) index of Alparone et al. (2008) is
// (1 - D_lambda)(1 - D_s), where D_lambda measures the change in inter-band
// similarity and D_s the change in the spectral-to-pan similarity, both through
// the universal image quality index Q of Wang and Bovik (2002) averaged over
// non-overlapping blocks. A perfect fusion scores 1.

#include <string>
#include <vector>

#include <Eigen/Core>

#include "model/raster/geo_raster.hpp"

namespace alphashape::ortho {

enum class PansharpenMethod { Brovey, GramSchmidt, Pca };

/// Parses a method name ("brovey", "gram_schmidt", "pca"; case-insensitive).
/// Throws ValueError on anything else.
PansharpenMethod parse_pansharpen_method(const std::string& name);

/// The canonical name of a method, for diagnostics and parameter choices.
const char* pansharpen_method_name(PansharpenMethod method);

struct PansharpenOptions {
    PansharpenMethod method = PansharpenMethod::GramSchmidt;
    /// Estimate and remove a subpixel shift between the pan and the
    /// multispectral intensity before fusing.
    bool coalign = true;
    /// Standard deviation of the Gaussian used to build the simulated
    /// low-resolution pan for gram_schmidt, in pan pixels. Must be >= 0.
    double blur_sigma = 1.0;
};

/// Bilinear resample of a single-channel plane onto `target`. A target cell
/// whose source coordinate falls outside the source grid reads the nearest
/// edge sample (clamped), so the result has no holes.
GeoRaster<float> resample_plane(const GeoRaster<float>& src, const RasterGrid& target);

/// Shifts `src` by (dx, dy) pan pixels with bilinear interpolation:
/// out(x, y) = src(x - dx, y - dy), clamped at the edges.
GeoRaster<float> shift_plane(const GeoRaster<float>& src, double dx, double dy);

/// Phase-correlation shift between `reference` and `moving`, both on the same
/// grid. Returns the (dx, dy) to pass to shift_plane(moving, dx, dy) so the
/// shifted moving plane lines up with the reference. Subpixel; the estimate is
/// computed on a window of at most 256 cells per side and scaled back.
Eigen::Vector2d estimate_shift(const GeoRaster<float>& reference,
                               const GeoRaster<float>& moving);

/// Fuses `ms` (one plane per band, all on the pan grid) with `pan` (same grid).
/// Returns one fused plane per input band, on the pan grid. Throws ValueError
/// for an empty stack, mismatched grids, or a negative blur_sigma.
std::vector<GeoRaster<float>> pansharpen(const std::vector<GeoRaster<float>>& ms,
                                         const GeoRaster<float>& pan,
                                         const PansharpenOptions& options = {});

/// The QNR decomposition. `qnr` is (1 - d_lambda)(1 - d_s).
struct QnrResult {
    double qnr = 1.0;
    double d_lambda = 0.0;
    double d_s = 0.0;
};

/// QNR of a fusion. Every plane must be on the same grid: `ms_low` is the
/// low-resolution stack upsampled to the fused grid, `ms_fused` the fusion,
/// `pan_high` the pan band, and `pan_low` the low-resolution pan upsampled to
/// the same grid. `block` is the side of the non-overlapping Q blocks.
QnrResult quality_no_relation(const std::vector<GeoRaster<float>>& ms_low,
                              const std::vector<GeoRaster<float>>& ms_fused,
                              const GeoRaster<float>& pan_high,
                              const GeoRaster<float>& pan_low, int block = 32);

}  // namespace alphashape::ortho
