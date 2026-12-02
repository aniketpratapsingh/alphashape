#include "common/algorithm/photos/image_quality.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>

#if defined(ALPHASHAPE_HAVE_OPENMP)
#include <omp.h>
#endif

#include "image/operators/downsample.hpp"

namespace alphashape {

namespace {

/// Partial sums of one block of rows.
struct BlockSums {
    double count = 0.0;
    double sum_i = 0.0;
    double sum_ii = 0.0;
    double sum_l = 0.0;
    double sum_ll = 0.0;
};

BlockSums reduce_rows(const FloatImage& image, int y_begin, int y_end) {
    BlockSums sums;
    const int width = image.width();
    for (int y = y_begin; y < y_end; ++y) {
        for (int x = 1; x < width - 1; ++x) {
            const double centre = static_cast<double>(image.at(x, y));
            const double laplacian = static_cast<double>(image.at(x - 1, y)) +
                                     static_cast<double>(image.at(x + 1, y)) +
                                     static_cast<double>(image.at(x, y - 1)) +
                                     static_cast<double>(image.at(x, y + 1)) -
                                     4.0 * centre;
            sums.count += 1.0;
            sums.sum_i += centre;
            sums.sum_ii += centre * centre;
            sums.sum_l += laplacian;
            sums.sum_ll += laplacian * laplacian;
        }
    }
    return sums;
}

}  // namespace

FloatImage quality_working_copy(const FloatImage& luminance) {
    int factor = 1;
    int longest = std::max(luminance.width(), luminance.height());
    while (longest > kQualityWorkingLongSide) {
        factor *= 2;
        longest = (longest + 1) / 2;
    }
    if (factor == 1) {
        return luminance;
    }
    return downsample_box(luminance, factor);
}

double image_sharpness(const FloatImage& luminance, int threads) {
    const int width = luminance.width();
    const int height = luminance.height();
    if (width < 3 || height < 3) {
        return 0.0;
    }
    // Interior rows 1 .. height-2, cut into fixed-size blocks.
    const int first = 1;
    const int last = height - 1;
    const int blocks = (last - first + kQualityBlockRows - 1) / kQualityBlockRows;
    std::vector<BlockSums> partial(static_cast<std::size_t>(blocks));
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(static) num_threads(std::max(1, threads))
#endif
    for (int b = 0; b < blocks; ++b) {
        const int begin = first + b * kQualityBlockRows;
        const int end = std::min(last, begin + kQualityBlockRows);
        partial[static_cast<std::size_t>(b)] = reduce_rows(luminance, begin, end);
    }
    (void)threads;  // used only by the OpenMP clause

    BlockSums total;
    for (const BlockSums& block : partial) {  // fixed order
        total.count += block.count;
        total.sum_i += block.sum_i;
        total.sum_ii += block.sum_ii;
        total.sum_l += block.sum_l;
        total.sum_ll += block.sum_ll;
    }
    if (!(total.count > 0.0)) {
        return 0.0;
    }
    const double mean_i = total.sum_i / total.count;
    const double var_i = std::max(0.0, total.sum_ii / total.count - mean_i * mean_i);
    const double mean_l = total.sum_l / total.count;
    const double var_l = std::max(0.0, total.sum_ll / total.count - mean_l * mean_l);
    // Below this the image is flat for all practical purposes (variance of
    // an 8-bit luminance image in 0..1 units); dividing would only amplify noise.
    constexpr double kMinVariance = 1e-10;
    if (!(var_i > kMinVariance)) {
        return 0.0;
    }
    return var_l / var_i;
}

std::vector<double> rank_normalise(const std::vector<double>& values) {
    const std::size_t n = values.size();
    std::vector<double> out(n, 0.5);
    if (n < 2) {
        return out;
    }
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), std::size_t{0});
    const auto key = [&values](std::size_t i) {
        return std::isfinite(values[i]) ? values[i]
                                        : -std::numeric_limits<double>::infinity();
    };
    std::stable_sort(order.begin(), order.end(),
                     [&key](std::size_t a, std::size_t b) { return key(a) < key(b); });
    std::size_t i = 0;
    while (i < n) {
        std::size_t j = i;
        while (j + 1 < n && key(order[j + 1]) == key(order[i])) {
            ++j;
        }
        const double rank = 0.5 * static_cast<double>(i + j);  // average rank
        for (std::size_t k = i; k <= j; ++k) {
            out[order[k]] = rank / static_cast<double>(n - 1);
        }
        i = j + 1;
    }
    return out;
}

}  // namespace alphashape
