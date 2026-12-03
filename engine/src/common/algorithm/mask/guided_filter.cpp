#include "common/algorithm/mask/guided_filter.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "base/utils/error.hpp"

namespace alphashape::mask {

namespace {

std::size_t index_of(int x, int y, int width) {
    return static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
           static_cast<std::size_t>(x);
}

}  // namespace

std::vector<float> box_mean(const std::vector<float>& plane, int width, int height, int radius) {
    if (radius < 0) {
        throw ValueError("box_mean: the radius must be >= 0");
    }
    if (width <= 0 || height <= 0) {
        throw ValueError("box_mean: the size must be positive");
    }
    if (plane.size() != static_cast<std::size_t>(width) * static_cast<std::size_t>(height)) {
        throw ValueError("box_mean: the plane does not hold width * height values");
    }
    // Horizontal pass: running sums per row, in double so that a 20 MP plane
    // does not lose precision.
    std::vector<float> rows(plane.size());
    std::vector<double> prefix(static_cast<std::size_t>(width) + 1U);
    for (int y = 0; y < height; ++y) {
        prefix[0] = 0.0;
        for (int x = 0; x < width; ++x) {
            prefix[static_cast<std::size_t>(x) + 1U] =
                prefix[static_cast<std::size_t>(x)] +
                static_cast<double>(plane[index_of(x, y, width)]);
        }
        for (int x = 0; x < width; ++x) {
            const int x0 = std::max(0, x - radius);
            const int x1 = std::min(width - 1, x + radius);
            const double sum = prefix[static_cast<std::size_t>(x1) + 1U] -
                               prefix[static_cast<std::size_t>(x0)];
            rows[index_of(x, y, width)] = static_cast<float>(sum / static_cast<double>(x1 - x0 + 1));
        }
    }
    // Vertical pass: one running sum per column, advanced row by row.
    std::vector<float> out(plane.size());
    std::vector<double> column(static_cast<std::size_t>(width), 0.0);
    for (int y = 0; y <= std::min(radius, height - 1); ++y) {
        for (int x = 0; x < width; ++x) {
            column[static_cast<std::size_t>(x)] += static_cast<double>(rows[index_of(x, y, width)]);
        }
    }
    for (int y = 0; y < height; ++y) {
        if (y > 0) {
            const int add = y + radius;
            const int drop = y - radius - 1;
            for (int x = 0; x < width; ++x) {
                double& sum = column[static_cast<std::size_t>(x)];
                if (add < height) {
                    sum += static_cast<double>(rows[index_of(x, add, width)]);
                }
                if (drop >= 0) {
                    sum -= static_cast<double>(rows[index_of(x, drop, width)]);
                }
            }
        }
        const int y0 = std::max(0, y - radius);
        const int y1 = std::min(height - 1, y + radius);
        const double count = static_cast<double>(y1 - y0 + 1);
        for (int x = 0; x < width; ++x) {
            out[index_of(x, y, width)] =
                static_cast<float>(column[static_cast<std::size_t>(x)] / count);
        }
    }
    return out;
}

FloatImage guided_filter(const FloatImage& guide, const FloatImage& input, int radius,
                         double eps) {
    if (guide.empty() || guide.width() != input.width() || guide.height() != input.height()) {
        throw ValueError("guided_filter: the guide and the input must be non-empty and the "
                         "same size");
    }
    if (radius < 0) {
        throw ValueError("guided_filter: the radius must be >= 0");
    }
    if (!(eps >= 0.0)) {
        throw ValueError("guided_filter: eps must be >= 0");
    }
    const int w = guide.width();
    const int h = guide.height();
    const std::vector<float>& I = guide.pixels();
    const std::vector<float>& p = input.pixels();
    const std::size_t n = I.size();

    std::vector<float> mean_i = box_mean(I, w, h, radius);
    std::vector<float> mean_p = box_mean(p, w, h, radius);
    std::vector<float> scratch(n);
    for (std::size_t i = 0; i < n; ++i) {
        scratch[i] = I[i] * I[i];
    }
    std::vector<float> a = box_mean(scratch, w, h, radius);  // corr(I, I), then a
    for (std::size_t i = 0; i < n; ++i) {
        scratch[i] = I[i] * p[i];
    }
    std::vector<float> b = box_mean(scratch, w, h, radius);  // corr(I, p), then b
    for (std::size_t i = 0; i < n; ++i) {
        const double mi = static_cast<double>(mean_i[i]);
        const double mp = static_cast<double>(mean_p[i]);
        const double variance = std::max(0.0, static_cast<double>(a[i]) - mi * mi);
        const double covariance = static_cast<double>(b[i]) - mi * mp;
        const double denominator = variance + eps;
        const double slope = denominator > 0.0 ? covariance / denominator : 0.0;
        a[i] = static_cast<float>(slope);
        b[i] = static_cast<float>(mp - slope * mi);
    }
    const std::vector<float> mean_a = box_mean(a, w, h, radius);
    const std::vector<float> mean_b = box_mean(b, w, h, radius);
    FloatImage out(w, h);
    std::vector<float>& q = out.pixels();
    for (std::size_t i = 0; i < n; ++i) {
        q[i] = mean_a[i] * I[i] + mean_b[i];
    }
    return out;
}

Mask refine_edges(const Mask& binary, const FloatImage& guide, int radius, double eps) {
    if (!binary.is_valid() || guide.width() != binary.width || guide.height() != binary.height) {
        throw ValueError("refine_edges: the mask must be valid and the guide the same size");
    }
    FloatImage input(binary.width, binary.height);
    std::vector<float>& values = input.pixels();
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = mask_byte_set(binary.data[i]) ? 1.0F : 0.0F;
    }
    const FloatImage filtered = guided_filter(guide, input, radius, eps);
    Mask out = binary;
    const std::vector<float>& q = filtered.pixels();
    for (std::size_t i = 0; i < q.size(); ++i) {
        out.data[i] = q[i] >= 0.5F ? 255 : 0;
    }
    return out;
}

}  // namespace alphashape::mask
