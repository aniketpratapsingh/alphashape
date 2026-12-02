#pragma once

/// @file vignetting.hpp
/// @brief Lens vignetting (light falloff towards the frame edge): model, fit
/// and correction (WP-15.11, CAL-05).
///
/// ## Model
///
/// A photograph of a scene with true radiance L is recorded as
/// `I(p) = L(p) * s(p)`, where `s` is the sensor's relative sensitivity, equal
/// to 1 at the principal point. We write `s = 1 + P`, and the correction that
/// flattens an image is the multiplicative gain
///
///     gain(p) = 1 / (1 + P(p)).
///
/// Coordinates are normalised so that the whole frame lies inside the unit
/// disc: with the principal point (ppx, ppy) = (W/2 + cx, H/2 + cy) and
/// `R = 0.5 * hypot(W, H)`,
///
///     x = (u - ppx) / R,  y = (v - ppy) / R,  r = hypot(x, y).
///
/// Two families share the container:
///
///  * `Radial` (the default): `P(r) = c1 r + c2 r^2 + c3 r^3`, truncated at
///    `degree` (1..3). Rotationally symmetric about the principal point.
///  * `Bivariate`: the fallback for lenses whose falloff is not rotationally
///    symmetric about the principal point (a decentred lens element, a
///    sensor-shifted body). `P(x, y)` is a polynomial in x and y with every
///    monomial of total degree 1..`degree` and no constant term (the constant
///    is fixed by `s = 1` at the principal point). Monomials are ordered by
///    total degree d, then by the exponent of y rising: for d = 2 that is
///    x^2, x*y, y^2. Degree 3 has 9 coefficients (10 with the constant).
///
/// The coefficients and the exact monomial order are this project's own
/// convention; they are not interchangeable with any other tool's.
///
/// ## Estimation
///
/// With no uniform target available the falloff is recovered from the one
/// thing common to many photographs of varied content: it is the same in all
/// of them. Each image is reduced to a coarse grid of cell luminances
/// (saturated and near-black pixels excluded). Per image the log-luminances
/// are divided by the image's own median (so exposure differences vanish), then
/// the per-cell geometric mean over the images is taken: content averages
/// towards a constant while `s` does not. The result S(p) is fitted by linear
/// least squares (SVD) to `S(p) = k * (1 + P(p))`, with `k` a free intercept
/// absorbing the unknown overall level, then `c = a / k`. At least three
/// images are needed; more varied content gives a better fit. A scene whose
/// brightness trends systematically towards one side in every image is
/// indistinguishable from vignetting, which is why uniform surfaces (a plate
/// or an overcast sky) are the best input.

#include <cstddef>
#include <vector>

#include "model/camera/calibration.hpp"

namespace alphashape {

class Image;

struct Vignetting {
    enum class Model { Radial, Bivariate };

    Model model = Model::Radial;
    int degree = 3;               ///< 1..3
    std::vector<double> coeffs;   ///< see the file comment for the layout

    /// A default-constructed Vignetting has no coefficients and means "none".
    bool empty() const { return coeffs.empty(); }

    /// Number of coefficients a model of this family and degree has.
    static std::size_t term_count(Model model, int degree);

    /// True when the degree is in range and `coeffs` has the right length and
    /// is finite.
    bool valid() const;

    /// `1 + P` at normalised coordinates (the relative sensitivity). Returns 1
    /// for an empty model.
    double sensitivity(double x, double y) const;

    /// Correction gain `1 / (1 + P)` at normalised radius `r`. For a Bivariate
    /// model the point is (r, 0). The denominator is floored at 0.05 so a bad
    /// fit cannot produce an unbounded gain.
    double gain(double r) const;
    double gain(double x, double y) const;

    bool operator==(const Vignetting& other) const {
        return model == other.model && degree == other.degree &&
               coeffs == other.coeffs;
    }
};

/// Normalised coordinates of pixel position (u, v) in an image of
/// `image_width` x `image_height` pixels, using the calibration's principal
/// point (scaled when the image size differs from the calibration's).
void vignetting_coordinates(const Calibration& calibration, int image_width,
                            int image_height, double u, double v, double& x,
                            double& y);

/// One image reduced to a coarse luminance grid for estimation.
struct VignettingGrid {
    int image_width = 0;
    int image_height = 0;
    int cell = 1;                 ///< cell side in image pixels
    int cols = 0;
    int rows = 0;
    /// Mean luminance (0..255) of the valid pixels in each cell, row-major;
    /// a negative value marks a cell with too few valid pixels.
    std::vector<float> value;
};

/// Reduce an 8-bit image to a grid with about `cells_long` cells along its
/// long side. A pixel is valid when every channel lies within
/// [`dark_limit`, `saturation_limit`]; a cell is valid when at least half of
/// its pixels are.
VignettingGrid make_vignetting_grid(const Image& image, int cells_long = 64,
                                    int dark_limit = 8, int saturation_limit = 247);

struct VignettingFitReport {
    int images = 0;
    int cells = 0;           ///< cells that entered the least-squares fit
    double rms_residual = 0; ///< RMS of (S - k(1+P)) / k over those cells
};

/// Fit a vignetting model from >= 3 grids that share one sensor. Throws
/// ValueError for fewer than three grids, grids of differing geometry, an
/// invalid degree, too few valid cells, or a fit whose sensitivity is not
/// positive over the frame (the input did not contain a recoverable falloff).
Vignetting fit_vignetting(const std::vector<VignettingGrid>& grids,
                          const Calibration& calibration,
                          Vignetting::Model model = Vignetting::Model::Radial,
                          int degree = 3, VignettingFitReport* report = nullptr);

/// Multiply every channel by the vignetting gain, in place (round-to-nearest,
/// clamped to 255). Off by default: nothing calls this unless a consumer
/// (ConvertImages' `calibrate_colors`, texture baking) asks for it. An empty
/// model leaves the image untouched.
void apply_vignetting(Image& image, const Vignetting& vignetting,
                      const Calibration& calibration);

}  // namespace alphashape
