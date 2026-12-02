#include "model/camera/vignetting.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

#include <Eigen/Dense>

#include "base/utils/error.hpp"
#include "base/utils/omp.hpp"
#include "image/image.hpp"

namespace alphashape {
namespace {

constexpr double kMinimumSensitivity = 0.05;

std::size_t sz(int value) { return static_cast<std::size_t>(value); }

/// Evaluate every basis term of the family at (x, y) into `out`.
void basis(Vignetting::Model model, int degree, double x, double y, double* out) {
    if (model == Vignetting::Model::Radial) {
        const double r = std::hypot(x, y);
        double power = 1.0;
        for (int k = 0; k < degree; ++k) {
            power *= r;
            out[k] = power;
        }
        return;
    }
    std::size_t index = 0;
    for (int d = 1; d <= degree; ++d) {
        for (int j = 0; j <= d; ++j) {
            out[index++] = std::pow(x, d - j) * std::pow(y, j);
        }
    }
}

void check_degree(int degree) {
    if (degree < 1 || degree > 3) {
        throw ValueError("vignetting: degree must be 1, 2 or 3");
    }
}

}  // namespace

std::size_t Vignetting::term_count(Model model, int degree) {
    if (degree < 1 || degree > 3) {
        return 0;
    }
    if (model == Model::Radial) {
        return static_cast<std::size_t>(degree);
    }
    return static_cast<std::size_t>(degree * (degree + 3) / 2);
}

bool Vignetting::valid() const {
    if (coeffs.size() != term_count(model, degree)) {
        return false;
    }
    return std::all_of(coeffs.begin(), coeffs.end(),
                       [](double c) { return std::isfinite(c); });
}

double Vignetting::sensitivity(double x, double y) const {
    if (coeffs.empty()) {
        return 1.0;
    }
    double terms[16];
    basis(model, degree, x, y, terms);
    double value = 1.0;
    for (std::size_t i = 0; i < coeffs.size() && i < 16; ++i) {
        value += coeffs[i] * terms[i];
    }
    return value;
}

double Vignetting::gain(double r) const { return gain(r, 0.0); }

double Vignetting::gain(double x, double y) const {
    return 1.0 / std::max(sensitivity(x, y), kMinimumSensitivity);
}

void vignetting_coordinates(const Calibration& calibration, int image_width,
                            int image_height, double u, double v, double& x,
                            double& y) {
    double scale_x = 1.0;
    double scale_y = 1.0;
    if (calibration.width > 0 && calibration.height > 0) {
        scale_x = static_cast<double>(image_width) / calibration.width;
        scale_y = static_cast<double>(image_height) / calibration.height;
    }
    const double ppx = 0.5 * image_width + calibration.cx * scale_x;
    const double ppy = 0.5 * image_height + calibration.cy * scale_y;
    const double radius =
        0.5 * std::hypot(static_cast<double>(image_width), static_cast<double>(image_height));
    x = (u - ppx) / radius;
    y = (v - ppy) / radius;
}

VignettingGrid make_vignetting_grid(const Image& image, int cells_long,
                                    int dark_limit, int saturation_limit) {
    if (image.empty()) {
        throw ValueError("vignetting: empty image");
    }
    if (cells_long < 4) {
        throw ValueError("vignetting: cells_long must be at least 4");
    }
    VignettingGrid grid;
    grid.image_width = image.width();
    grid.image_height = image.height();
    const int long_side = std::max(image.width(), image.height());
    grid.cell = std::max(1, long_side / cells_long);
    grid.cols = image.width() / grid.cell;
    grid.rows = image.height() / grid.cell;
    if (grid.cols < 2 || grid.rows < 2) {
        throw ValueError("vignetting: image is too small");
    }
    grid.value.assign(sz(grid.cols) * sz(grid.rows), -1.0F);
    const int channels = image.channels();
    const int cell = grid.cell;
    const int needed = (cell * cell + 1) / 2;
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (int row = 0; row < grid.rows; ++row) {
        for (int col = 0; col < grid.cols; ++col) {
            double sum = 0.0;
            int count = 0;
            for (int dy = 0; dy < cell; ++dy) {
                const std::size_t pixel_row = sz(row * cell + dy);
                const std::uint8_t* line =
                    image.data() + pixel_row * sz(image.width()) * sz(channels) +
                    sz(col * cell) * sz(channels);
                for (int dx = 0; dx < cell; ++dx) {
                    const std::uint8_t* px = line + sz(dx) * sz(channels);
                    bool ok = true;
                    int total = 0;
                    for (int c = 0; c < channels; ++c) {
                        const int v = px[c];
                        if (v < dark_limit || v > saturation_limit) {
                            ok = false;
                            break;
                        }
                        total += v;
                    }
                    if (ok) {
                        sum += static_cast<double>(total) / channels;
                        ++count;
                    }
                }
            }
            if (count >= needed) {
                grid.value[sz(row) * sz(grid.cols) + sz(col)] =
                    static_cast<float>(sum / count);
            }
        }
    }
    return grid;
}

Vignetting fit_vignetting(const std::vector<VignettingGrid>& grids,
                          const Calibration& calibration, Vignetting::Model model,
                          int degree, VignettingFitReport* report) {
    check_degree(degree);
    if (grids.size() < 3) {
        throw ValueError("vignetting: at least 3 images are required, got " +
                         std::to_string(grids.size()));
    }
    const VignettingGrid& first = grids.front();
    for (const VignettingGrid& g : grids) {
        if (g.image_width != first.image_width || g.image_height != first.image_height ||
            g.cell != first.cell || g.cols != first.cols || g.rows != first.rows) {
            throw ValueError("vignetting: images of one fit must share a size");
        }
    }
    const std::size_t cell_count = first.value.size();
    std::vector<double> log_sum(cell_count, 0.0);
    std::vector<int> counts(cell_count, 0);
    for (const VignettingGrid& g : grids) {
        std::vector<double> logs;
        logs.reserve(cell_count);
        for (float v : g.value) {
            if (v > 0.0F) {
                logs.push_back(std::log(static_cast<double>(v)));
            }
        }
        if (logs.size() < cell_count / 4) {
            continue;  // mostly saturated or dark: it carries no usable signal
        }
        std::nth_element(logs.begin(),
                         logs.begin() + static_cast<std::ptrdiff_t>(logs.size() / 2),
                         logs.end());
        const double median = logs[logs.size() / 2];
        for (std::size_t i = 0; i < cell_count; ++i) {
            if (g.value[i] > 0.0F) {
                log_sum[i] += std::log(static_cast<double>(g.value[i])) - median;
                ++counts[i];
            }
        }
    }
    const int usable = static_cast<int>(
        std::count_if(grids.begin(), grids.end(), [&](const VignettingGrid& g) {
            std::size_t valid = 0;
            for (float v : g.value) valid += v > 0.0F ? 1 : 0;
            return valid >= cell_count / 4;
        }));
    if (usable < 3) {
        throw ValueError(
            "vignetting: fewer than 3 images have enough unsaturated pixels");
    }
    const int min_count = std::max(2, (usable + 1) / 2);

    const std::size_t terms = Vignetting::term_count(model, degree);
    std::vector<std::size_t> used;
    for (std::size_t i = 0; i < cell_count; ++i) {
        if (counts[i] >= min_count) {
            used.push_back(i);
        }
    }
    if (used.size() < 4 * (terms + 1)) {
        throw ValueError("vignetting: too few valid image regions to fit");
    }
    const Eigen::Index rows = static_cast<Eigen::Index>(used.size());
    const Eigen::Index cols = static_cast<Eigen::Index>(terms) + 1;
    Eigen::MatrixXd design(rows, cols);
    Eigen::VectorXd target(rows);
    double terms_buffer[16];
    for (Eigen::Index r = 0; r < rows; ++r) {
        const std::size_t cell_index = used[static_cast<std::size_t>(r)];
        const int col = static_cast<int>(cell_index % sz(first.cols));
        const int row = static_cast<int>(cell_index / sz(first.cols));
        double x = 0.0;
        double y = 0.0;
        vignetting_coordinates(calibration, first.image_width, first.image_height,
                               (col + 0.5) * first.cell, (row + 0.5) * first.cell, x, y);
        basis(model, degree, x, y, terms_buffer);
        const double weight = std::sqrt(static_cast<double>(counts[cell_index]));
        design(r, 0) = weight;
        for (std::size_t t = 0; t < terms; ++t) {
            design(r, static_cast<Eigen::Index>(t) + 1) = weight * terms_buffer[t];
        }
        target(r) = weight * std::exp(log_sum[cell_index] / static_cast<double>(counts[cell_index]));
    }
    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(
        design, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const Eigen::VectorXd solution = svd.solve(target);
    const double k = solution(0);
    if (!(k > 0.0) || !std::isfinite(k)) {
        throw ValueError("vignetting: the fit has no positive overall level");
    }
    Vignetting out;
    out.model = model;
    out.degree = degree;
    out.coeffs.resize(terms);
    for (std::size_t t = 0; t < terms; ++t) {
        out.coeffs[t] = solution(static_cast<Eigen::Index>(t) + 1) / k;
    }
    // The sensitivity must stay positive over the whole frame (the unit disc);
    // a polynomial fitted to content-dominated data can dive through zero.
    for (int i = 0; i <= 20; ++i) {
        for (int j = -20; j <= 20; ++j) {
            const double x = i / 20.0;
            const double y = j / 20.0;
            if (std::hypot(x, y) > 1.0) {
                continue;
            }
            if (!(out.sensitivity(x, y) > 0.1)) {
                throw ValueError(
                    "vignetting: the images do not contain a recoverable falloff "
                    "(fitted sensitivity is not positive across the frame)");
            }
        }
    }
    if (report != nullptr) {
        report->images = usable;
        report->cells = static_cast<int>(used.size());
        const Eigen::VectorXd residual = design * solution - target;
        report->rms_residual =
            std::sqrt(residual.squaredNorm() / static_cast<double>(rows)) / k;
    }
    return out;
}

void apply_vignetting(Image& image, const Vignetting& vignetting,
                      const Calibration& calibration) {
    if (image.empty() || vignetting.empty()) {
        return;
    }
    if (!vignetting.valid()) {
        throw ValueError("apply_vignetting: invalid vignetting model");
    }
    const int width = image.width();
    const int height = image.height();
    const int channels = image.channels();
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (int y = 0; y < height; ++y) {
        std::uint8_t* line = image.data() + sz(y) * sz(width) * sz(channels);
        for (int x = 0; x < width; ++x) {
            double nx = 0.0;
            double ny = 0.0;
            vignetting_coordinates(calibration, width, height, x + 0.5, y + 0.5, nx, ny);
            const double gain = vignetting.gain(nx, ny);
            for (int c = 0; c < channels; ++c) {
                std::uint8_t& value = line[sz(x) * sz(channels) + sz(c)];
                value = static_cast<std::uint8_t>(
                    std::clamp(std::lround(static_cast<double>(value) * gain), 0L, 255L));
            }
        }
    }
}

}  // namespace alphashape
