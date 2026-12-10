#include "common/algorithm/ortho/pansharpen.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>

#include "base/utils/error.hpp"

namespace alphashape::ortho {
namespace {

constexpr double kPi = 3.14159265358979323846;

/// Bilinear sample of a single-channel plane at continuous pixel-index
/// coordinates (the centre of pixel (c, r) is at (c, r)). Coordinates outside
/// the grid clamp to the nearest edge sample.
double sample_bilinear(const GeoRaster<float>& plane, double fx, double fy) {
    const int w = plane.grid.width;
    const int h = plane.grid.height;
    const double cx = std::clamp(fx, 0.0, static_cast<double>(w - 1));
    const double cy = std::clamp(fy, 0.0, static_cast<double>(h - 1));
    const int x0 = static_cast<int>(std::floor(cx));
    const int y0 = static_cast<int>(std::floor(cy));
    const int x1 = std::min(x0 + 1, w - 1);
    const int y1 = std::min(y0 + 1, h - 1);
    const double tx = cx - static_cast<double>(x0);
    const double ty = cy - static_cast<double>(y0);
    const double v00 = static_cast<double>(plane.at(x0, y0));
    const double v10 = static_cast<double>(plane.at(x1, y0));
    const double v01 = static_cast<double>(plane.at(x0, y1));
    const double v11 = static_cast<double>(plane.at(x1, y1));
    const double top = v00 * (1.0 - tx) + v10 * tx;
    const double bottom = v01 * (1.0 - tx) + v11 * tx;
    return top * (1.0 - ty) + bottom * ty;
}

/// Mean and population standard deviation over the finite cells.
std::pair<double, double> mean_std(const std::vector<float>& data) {
    double sum = 0.0;
    std::size_t count = 0;
    for (const float v : data) {
        if (std::isfinite(v)) {
            sum += static_cast<double>(v);
            ++count;
        }
    }
    if (count == 0) {
        return {0.0, 0.0};
    }
    const double mean = sum / static_cast<double>(count);
    double var = 0.0;
    for (const float v : data) {
        if (std::isfinite(v)) {
            const double d = static_cast<double>(v) - mean;
            var += d * d;
        }
    }
    var /= static_cast<double>(count);
    return {mean, std::sqrt(std::max(var, 0.0))};
}

/// Separable Gaussian blur with clamped edges. `sigma` <= 0 returns a copy.
GeoRaster<float> gaussian_blur(const GeoRaster<float>& src, double sigma) {
    if (!(sigma > 0.0)) {
        return src;
    }
    const int w = src.grid.width;
    const int h = src.grid.height;
    const int radius = std::max(1, static_cast<int>(std::ceil(3.0 * sigma)));
    std::vector<double> kernel(static_cast<std::size_t>(2 * radius + 1));
    double total = 0.0;
    for (int i = -radius; i <= radius; ++i) {
        const double d = static_cast<double>(i);
        const double v = std::exp(-(d * d) / (2.0 * sigma * sigma));
        kernel[static_cast<std::size_t>(i + radius)] = v;
        total += v;
    }
    for (double& v : kernel) {
        v /= total;
    }
    std::vector<float> tmp(static_cast<std::size_t>(w) * static_cast<std::size_t>(h));
    for (int row = 0; row < h; ++row) {
        for (int col = 0; col < w; ++col) {
            double acc = 0.0;
            for (int k = -radius; k <= radius; ++k) {
                const int c = std::clamp(col + k, 0, w - 1);
                acc += kernel[static_cast<std::size_t>(k + radius)] *
                       static_cast<double>(src.at(c, row));
            }
            tmp[static_cast<std::size_t>(row) * static_cast<std::size_t>(w) +
                static_cast<std::size_t>(col)] = static_cast<float>(acc);
        }
    }
    GeoRaster<float> out;
    out.grid = src.grid;
    out.channels = 1;
    out.data.assign(static_cast<std::size_t>(w) * static_cast<std::size_t>(h), 0.0F);
    for (int row = 0; row < h; ++row) {
        for (int col = 0; col < w; ++col) {
            double acc = 0.0;
            for (int k = -radius; k <= radius; ++k) {
                const int r = std::clamp(row + k, 0, h - 1);
                acc += kernel[static_cast<std::size_t>(k + radius)] *
                       static_cast<double>(
                           tmp[static_cast<std::size_t>(r) * static_cast<std::size_t>(w) +
                               static_cast<std::size_t>(col)]);
            }
            out.at(col, row) = static_cast<float>(acc);
        }
    }
    return out;
}

/// Mean of the planes, cell by cell.
GeoRaster<float> mean_plane(const std::vector<GeoRaster<float>>& planes) {
    GeoRaster<float> out;
    out.grid = planes.front().grid;
    out.channels = 1;
    const std::size_t cells = planes.front().data.size();
    out.data.assign(cells, 0.0F);
    const double inv = 1.0 / static_cast<double>(planes.size());
    for (const GeoRaster<float>& plane : planes) {
        for (std::size_t i = 0; i < cells; ++i) {
            out.data[i] += static_cast<float>(static_cast<double>(plane.data[i]) * inv);
        }
    }
    return out;
}

/// Linear rescale of `src` to the mean and standard deviation of `target`.
GeoRaster<float> match_stats(const GeoRaster<float>& src, const GeoRaster<float>& target) {
    const auto [src_mean, src_std] = mean_std(src.data);
    const auto [dst_mean, dst_std] = mean_std(target.data);
    GeoRaster<float> out = src;
    const double scale = src_std > 0.0 ? dst_std / src_std : 0.0;
    for (float& v : out.data) {
        v = static_cast<float>((static_cast<double>(v) - src_mean) * scale + dst_mean);
    }
    return out;
}

// --- radix-2 FFT ---------------------------------------------------------

using Complex = std::complex<double>;

void fft1d(std::vector<Complex>& a, bool inverse) {
    const std::size_t n = a.size();
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1;
        for (; (j & bit) != 0; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(a[i], a[j]);
        }
    }
    for (std::size_t len = 2; len <= n; len <<= 1) {
        const double ang = 2.0 * kPi / static_cast<double>(len) * (inverse ? 1.0 : -1.0);
        const Complex wlen(std::cos(ang), std::sin(ang));
        for (std::size_t i = 0; i < n; i += len) {
            Complex w(1.0, 0.0);
            const std::size_t half = len >> 1;
            for (std::size_t j = 0; j < half; ++j) {
                const Complex u = a[i + j];
                const Complex v = a[i + j + half] * w;
                a[i + j] = u + v;
                a[i + j + half] = u - v;
                w *= wlen;
            }
        }
    }
    if (inverse) {
        const double inv = 1.0 / static_cast<double>(n);
        for (Complex& v : a) {
            v *= inv;
        }
    }
}

/// In-place 2D FFT of an n x n row-major buffer.
void fft2d(std::vector<Complex>& a, std::size_t n, bool inverse) {
    std::vector<Complex> line(n);
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t col = 0; col < n; ++col) {
            line[col] = a[row * n + col];
        }
        fft1d(line, inverse);
        for (std::size_t col = 0; col < n; ++col) {
            a[row * n + col] = line[col];
        }
    }
    for (std::size_t col = 0; col < n; ++col) {
        for (std::size_t row = 0; row < n; ++row) {
            line[row] = a[row * n + col];
        }
        fft1d(line, inverse);
        for (std::size_t row = 0; row < n; ++row) {
            a[row * n + col] = line[row];
        }
    }
}

/// Parabolic subpixel offset of a peak at `centre` with neighbours `prev` and
/// `next` (all on a circular axis of length n).
double parabolic_offset(double prev, double centre, double next) {
    const double denom = prev - 2.0 * centre + next;
    if (std::abs(denom) < 1e-12) {
        return 0.0;
    }
    return 0.5 * (prev - next) / denom;
}

}  // namespace

PansharpenMethod parse_pansharpen_method(const std::string& name) {
    std::string lower;
    lower.reserve(name.size());
    for (const char c : name) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    if (lower == "brovey") {
        return PansharpenMethod::Brovey;
    }
    if (lower == "gram_schmidt" || lower == "gram-schmidt" || lower == "gramschmidt") {
        return PansharpenMethod::GramSchmidt;
    }
    if (lower == "pca") {
        return PansharpenMethod::Pca;
    }
    throw ValueError("pansharpen: unknown method '" + name +
                     "' (use brovey, gram_schmidt or pca)");
}

const char* pansharpen_method_name(PansharpenMethod method) {
    switch (method) {
        case PansharpenMethod::Brovey: return "brovey";
        case PansharpenMethod::GramSchmidt: return "gram_schmidt";
        case PansharpenMethod::Pca: return "pca";
    }
    return "gram_schmidt";
}

GeoRaster<float> resample_plane(const GeoRaster<float>& src, const RasterGrid& target) {
    if (src.channels != 1 || src.grid.width <= 0 || src.grid.height <= 0) {
        throw ValueError("pansharpen: the source plane is empty or multichannel");
    }
    GeoRaster<float> out;
    out.grid = target;
    out.channels = 1;
    out.data.assign(static_cast<std::size_t>(target.width) *
                        static_cast<std::size_t>(target.height),
                    0.0F);
    for (int row = 0; row < target.height; ++row) {
        for (int col = 0; col < target.width; ++col) {
            const Eigen::Vector2d world = target.pixel_center(col, row);
            const Eigen::Vector2d px = src.grid.to_pixel(world.x(), world.y());
            out.at(col, row) = static_cast<float>(
                sample_bilinear(src, px.x() - 0.5, px.y() - 0.5));
        }
    }
    return out;
}

GeoRaster<float> shift_plane(const GeoRaster<float>& src, double dx, double dy) {
    if (src.channels != 1 || src.grid.width <= 0 || src.grid.height <= 0) {
        throw ValueError("pansharpen: the source plane is empty or multichannel");
    }
    GeoRaster<float> out;
    out.grid = src.grid;
    out.channels = 1;
    out.data.assign(src.data.size(), 0.0F);
    for (int row = 0; row < src.grid.height; ++row) {
        for (int col = 0; col < src.grid.width; ++col) {
            out.at(col, row) = static_cast<float>(sample_bilinear(
                src, static_cast<double>(col) - dx, static_cast<double>(row) - dy));
        }
    }
    return out;
}

Eigen::Vector2d estimate_shift(const GeoRaster<float>& reference,
                               const GeoRaster<float>& moving) {
    if (reference.grid.width != moving.grid.width ||
        reference.grid.height != moving.grid.height) {
        throw ValueError("pansharpen: the two planes for co-alignment differ in size");
    }
    const int w = reference.grid.width;
    const int h = reference.grid.height;
    if (w < 8 || h < 8) {
        return Eigen::Vector2d::Zero();
    }
    // Largest power of two that fits, capped at 256 cells per side.
    std::size_t n = 8;
    while (n * 2 <= static_cast<std::size_t>(std::min(w, h)) && n < 256) {
        n *= 2;
    }
    const int x0 = (w - static_cast<int>(n)) / 2;
    const int y0 = (h - static_cast<int>(n)) / 2;

    std::vector<Complex> a(n * n);
    std::vector<Complex> b(n * n);
    double mean_a = 0.0;
    double mean_b = 0.0;
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t col = 0; col < n; ++col) {
            mean_a += static_cast<double>(
                reference.at(x0 + static_cast<int>(col), y0 + static_cast<int>(row)));
            mean_b += static_cast<double>(
                moving.at(x0 + static_cast<int>(col), y0 + static_cast<int>(row)));
        }
    }
    const double inv_cells = 1.0 / static_cast<double>(n * n);
    mean_a *= inv_cells;
    mean_b *= inv_cells;
    for (std::size_t row = 0; row < n; ++row) {
        const double wy = 0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(row) /
                                               static_cast<double>(n - 1));
        for (std::size_t col = 0; col < n; ++col) {
            const double wx = 0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(col) /
                                                   static_cast<double>(n - 1));
            const double win = wx * wy;
            const double va =
                static_cast<double>(
                    reference.at(x0 + static_cast<int>(col), y0 + static_cast<int>(row))) -
                mean_a;
            const double vb =
                static_cast<double>(
                    moving.at(x0 + static_cast<int>(col), y0 + static_cast<int>(row))) -
                mean_b;
            a[row * n + col] = Complex(va * win, 0.0);
            b[row * n + col] = Complex(vb * win, 0.0);
        }
    }
    fft2d(a, n, false);
    fft2d(b, n, false);
    for (std::size_t i = 0; i < n * n; ++i) {
        const Complex cross = a[i] * std::conj(b[i]);
        const double mag = std::abs(cross);
        a[i] = mag > 1e-12 ? cross / mag : Complex(0.0, 0.0);
    }
    fft2d(a, n, true);

    std::size_t peak = 0;
    double peak_value = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n * n; ++i) {
        const double v = a[i].real();
        if (v > peak_value) {
            peak_value = v;
            peak = i;
        }
    }
    const std::size_t py = peak / n;
    const std::size_t px = peak % n;
    const auto at = [&a, n](std::size_t row, std::size_t col) {
        return a[(row % n) * n + (col % n)].real();
    };
    const double sub_x = parabolic_offset(at(py, px + n - 1), at(py, px), at(py, px + 1));
    const double sub_y = parabolic_offset(at(py + n - 1, px), at(py, px), at(py + 1, px));
    double dx = static_cast<double>(px) + sub_x;
    double dy = static_cast<double>(py) + sub_y;
    const double half = static_cast<double>(n) / 2.0;
    if (dx > half) {
        dx -= static_cast<double>(n);
    }
    if (dy > half) {
        dy -= static_cast<double>(n);
    }
    return Eigen::Vector2d(dx, dy);
}

namespace {

std::vector<GeoRaster<float>> fuse_brovey(const std::vector<GeoRaster<float>>& ms,
                                          const GeoRaster<float>& pan) {
    const GeoRaster<float> intensity = mean_plane(ms);
    std::vector<GeoRaster<float>> out;
    out.reserve(ms.size());
    for (const GeoRaster<float>& band : ms) {
        GeoRaster<float> fused = band;
        for (std::size_t i = 0; i < band.data.size(); ++i) {
            const double denom = static_cast<double>(intensity.data[i]);
            fused.data[i] = std::abs(denom) > 1e-9
                                ? static_cast<float>(static_cast<double>(band.data[i]) *
                                                     static_cast<double>(pan.data[i]) / denom)
                                : 0.0F;
        }
        out.push_back(std::move(fused));
    }
    return out;
}

std::vector<GeoRaster<float>> fuse_gram_schmidt(const std::vector<GeoRaster<float>>& ms,
                                                const GeoRaster<float>& pan, double sigma) {
    const std::size_t bands = ms.size();
    const std::size_t cells = ms.front().data.size();
    const GeoRaster<float> simulated = gaussian_blur(mean_plane(ms), sigma);
    const GeoRaster<float> matched = match_stats(pan, simulated);

    // Gram-Schmidt orthogonalisation of the multispectral bands. `basis` holds
    // the orthogonal components; `coeffs[l][k]` is the projection of band l on
    // component k (k < l), needed to invert the transform.
    std::vector<std::vector<double>> basis(bands, std::vector<double>(cells, 0.0));
    std::vector<std::vector<double>> coeffs(bands, std::vector<double>(bands, 0.0));
    for (std::size_t l = 0; l < bands; ++l) {
        std::vector<double> v(cells);
        for (std::size_t i = 0; i < cells; ++i) {
            v[i] = static_cast<double>(ms[l].data[i]);
        }
        for (std::size_t k = 0; k < l; ++k) {
            double dot = 0.0;
            double norm = 0.0;
            for (std::size_t i = 0; i < cells; ++i) {
                dot += v[i] * basis[k][i];
                norm += basis[k][i] * basis[k][i];
            }
            const double c = norm > 1e-12 ? dot / norm : 0.0;
            coeffs[l][k] = c;
            for (std::size_t i = 0; i < cells; ++i) {
                v[i] -= c * basis[k][i];
            }
        }
        basis[l] = std::move(v);
    }
    // Replace the first component with the matched pan.
    for (std::size_t i = 0; i < cells; ++i) {
        basis[0][i] = static_cast<double>(matched.data[i]);
    }
    // Inverse transform, then restore each band's original radiometry.
    std::vector<GeoRaster<float>> out;
    out.reserve(bands);
    for (std::size_t l = 0; l < bands; ++l) {
        GeoRaster<float> fused;
        fused.grid = ms[l].grid;
        fused.channels = 1;
        fused.data.assign(cells, 0.0F);
        for (std::size_t i = 0; i < cells; ++i) {
            double v = basis[l][i];
            for (std::size_t k = 0; k < l; ++k) {
                v += coeffs[l][k] * basis[k][i];
            }
            fused.data[i] = static_cast<float>(v);
        }
        out.push_back(match_stats(fused, ms[l]));
    }
    return out;
}

std::vector<GeoRaster<float>> fuse_pca(const std::vector<GeoRaster<float>>& ms,
                                       const GeoRaster<float>& pan) {
    const std::size_t bands = ms.size();
    const std::size_t cells = ms.front().data.size();
    std::vector<double> means(bands, 0.0);
    for (std::size_t l = 0; l < bands; ++l) {
        means[l] = mean_std(ms[l].data).first;
    }
    Eigen::MatrixXd cov = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(bands),
                                               static_cast<Eigen::Index>(bands));
    for (std::size_t l = 0; l < bands; ++l) {
        for (std::size_t m = l; m < bands; ++m) {
            double acc = 0.0;
            for (std::size_t i = 0; i < cells; ++i) {
                acc += (static_cast<double>(ms[l].data[i]) - means[l]) *
                       (static_cast<double>(ms[m].data[i]) - means[m]);
            }
            acc /= static_cast<double>(cells);
            cov(static_cast<Eigen::Index>(l), static_cast<Eigen::Index>(m)) = acc;
            cov(static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(l)) = acc;
        }
    }
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(cov);
    if (solver.info() != Eigen::Success) {
        throw Error("pansharpen: the PCA covariance decomposition failed");
    }
    // Eigen returns ascending eigenvalues; the first principal component is
    // the last eigenvector.
    const Eigen::MatrixXd vectors = solver.eigenvectors();
    const Eigen::Index last = static_cast<Eigen::Index>(bands) - 1;

    // Project onto the principal axes, replace PC1 with the matched pan, and
    // reconstruct.
    std::vector<std::vector<double>> scores(bands, std::vector<double>(cells, 0.0));
    for (std::size_t k = 0; k < bands; ++k) {
        for (std::size_t i = 0; i < cells; ++i) {
            double acc = 0.0;
            for (std::size_t l = 0; l < bands; ++l) {
                acc += vectors(static_cast<Eigen::Index>(l), static_cast<Eigen::Index>(k)) *
                       (static_cast<double>(ms[l].data[i]) - means[l]);
            }
            scores[k][i] = acc;
        }
    }
    GeoRaster<float> pc1;
    pc1.grid = ms.front().grid;
    pc1.channels = 1;
    pc1.data.assign(cells, 0.0F);
    for (std::size_t i = 0; i < cells; ++i) {
        pc1.data[i] = static_cast<float>(scores[static_cast<std::size_t>(last)][i]);
    }
    const GeoRaster<float> matched = match_stats(pan, pc1);
    for (std::size_t i = 0; i < cells; ++i) {
        scores[static_cast<std::size_t>(last)][i] = static_cast<double>(matched.data[i]);
    }
    std::vector<GeoRaster<float>> out;
    out.reserve(bands);
    for (std::size_t l = 0; l < bands; ++l) {
        GeoRaster<float> fused;
        fused.grid = ms[l].grid;
        fused.channels = 1;
        fused.data.assign(cells, 0.0F);
        for (std::size_t i = 0; i < cells; ++i) {
            double acc = means[l];
            for (std::size_t k = 0; k < bands; ++k) {
                acc += vectors(static_cast<Eigen::Index>(l), static_cast<Eigen::Index>(k)) *
                       scores[k][i];
            }
            fused.data[i] = static_cast<float>(acc);
        }
        out.push_back(match_stats(fused, ms[l]));
    }
    return out;
}

}  // namespace

std::vector<GeoRaster<float>> pansharpen(const std::vector<GeoRaster<float>>& ms,
                                         const GeoRaster<float>& pan,
                                         const PansharpenOptions& options) {
    if (ms.empty()) {
        throw ValueError("pansharpen: the multispectral stack is empty");
    }
    if (!(options.blur_sigma >= 0.0) || !std::isfinite(options.blur_sigma)) {
        throw ValueError("pansharpen: blur_sigma must be a finite value >= 0");
    }
    const RasterGrid& grid = pan.grid;
    if (grid.width <= 0 || grid.height <= 0) {
        throw ValueError("pansharpen: the pan band is empty");
    }
    for (const GeoRaster<float>& band : ms) {
        if (band.channels != 1 || band.grid.width != grid.width ||
            band.grid.height != grid.height) {
            throw ValueError("pansharpen: every multispectral band must be single-channel "
                             "and on the pan grid");
        }
    }

    std::vector<GeoRaster<float>> aligned = ms;
    if (options.coalign) {
        const GeoRaster<float> intensity = mean_plane(ms);
        const Eigen::Vector2d shift = estimate_shift(pan, intensity);
        if (std::abs(shift.x()) > 1e-6 || std::abs(shift.y()) > 1e-6) {
            for (GeoRaster<float>& band : aligned) {
                band = shift_plane(band, shift.x(), shift.y());
            }
        }
    }

    switch (options.method) {
        case PansharpenMethod::Brovey:
            return fuse_brovey(aligned, pan);
        case PansharpenMethod::GramSchmidt:
            return fuse_gram_schmidt(aligned, pan, options.blur_sigma);
        case PansharpenMethod::Pca:
            return fuse_pca(aligned, pan);
    }
    return fuse_gram_schmidt(aligned, pan, options.blur_sigma);
}

namespace {

/// The universal image quality index Q of Wang and Bovik (2002) over one block.
double block_q(const float* a, const float* b, int width, int height, int stride) {
    double mean_a = 0.0;
    double mean_b = 0.0;
    const double n = static_cast<double>(width) * static_cast<double>(height);
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            const std::size_t i = static_cast<std::size_t>(row) * static_cast<std::size_t>(stride) +
                                  static_cast<std::size_t>(col);
            mean_a += static_cast<double>(a[i]);
            mean_b += static_cast<double>(b[i]);
        }
    }
    mean_a /= n;
    mean_b /= n;
    double var_a = 0.0;
    double var_b = 0.0;
    double cov = 0.0;
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            const std::size_t i = static_cast<std::size_t>(row) * static_cast<std::size_t>(stride) +
                                  static_cast<std::size_t>(col);
            const double da = static_cast<double>(a[i]) - mean_a;
            const double db = static_cast<double>(b[i]) - mean_b;
            var_a += da * da;
            var_b += db * db;
            cov += da * db;
        }
    }
    var_a /= n;
    var_b /= n;
    cov /= n;
    const double denom = (var_a + var_b) * (mean_a * mean_a + mean_b * mean_b);
    if (std::abs(denom) < 1e-12) {
        return 1.0;
    }
    return 4.0 * cov * mean_a * mean_b / denom;
}

/// Mean Q over the non-overlapping `block` x `block` tiles of two planes.
double mean_q(const GeoRaster<float>& a, const GeoRaster<float>& b, int block) {
    const int w = a.grid.width;
    const int h = a.grid.height;
    double sum = 0.0;
    int count = 0;
    for (int row = 0; row + block <= h; row += block) {
        for (int col = 0; col + block <= w; col += block) {
            const std::size_t offset = static_cast<std::size_t>(row) *
                                           static_cast<std::size_t>(w) +
                                       static_cast<std::size_t>(col);
            sum += block_q(a.data.data() + offset, b.data.data() + offset, block, block, w);
            ++count;
        }
    }
    return count > 0 ? sum / static_cast<double>(count) : 1.0;
}

}  // namespace

QnrResult quality_no_relation(const std::vector<GeoRaster<float>>& ms_low,
                              const std::vector<GeoRaster<float>>& ms_fused,
                              const GeoRaster<float>& pan_high,
                              const GeoRaster<float>& pan_low, int block) {
    if (ms_low.empty() || ms_low.size() != ms_fused.size()) {
        throw ValueError("pansharpen: QNR needs matching low and fused stacks");
    }
    if (block < 2) {
        throw ValueError("pansharpen: the QNR block size must be at least 2");
    }
    const std::size_t bands = ms_low.size();
    double d_lambda = 0.0;
    double pairs = 0.0;
    for (std::size_t l = 0; l < bands; ++l) {
        for (std::size_t r = 0; r < bands; ++r) {
            if (l == r) {
                continue;
            }
            d_lambda += std::abs(mean_q(ms_fused[l], ms_fused[r], block) -
                                 mean_q(ms_low[l], ms_low[r], block));
            pairs += 1.0;
        }
    }
    if (pairs > 0.0) {
        d_lambda /= pairs;
    }
    double d_s = 0.0;
    for (std::size_t l = 0; l < bands; ++l) {
        d_s += std::abs(mean_q(ms_fused[l], pan_high, block) -
                        mean_q(ms_low[l], pan_low, block));
    }
    d_s /= static_cast<double>(bands);
    QnrResult result;
    result.d_lambda = d_lambda;
    result.d_s = d_s;
    result.qnr = (1.0 - d_lambda) * (1.0 - d_s);
    return result;
}

}  // namespace alphashape::ortho
