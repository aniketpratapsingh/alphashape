#include "common/algorithm/texture/ghosting.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace alphashape::texturing {
namespace {

double median_of(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    if (n % 2 == 1) {
        return v[n / 2];
    }
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/// Per-sample largest channel deviation from the per-channel median, in grey
/// levels, accumulated into `dev` with max.
void accumulate_deviation(const std::vector<ColourSample>& samples, std::vector<double>& dev) {
    const std::size_t n = samples.size();
    std::vector<double> column(n);
    double med[3];
    for (std::size_t c = 0; c < 3; ++c) {
        for (std::size_t i = 0; i < n; ++i) {
            column[i] = samples[i][c];
        }
        med[c] = median_of(column);
    }
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t c = 0; c < 3; ++c) {
            dev[i] = std::max(dev[i], std::abs(samples[i][c] - med[c]));
        }
    }
}

}  // namespace

std::vector<std::uint8_t> ghost_flags(const std::vector<ColourSample>& fine,
                                      const std::vector<ColourSample>& coarse,
                                      const GhostOptions& options) {
    const std::size_t n = fine.size();
    std::vector<std::uint8_t> flags(n, 0);
    if (n < static_cast<std::size_t>(std::max(options.min_views, 2))) {
        return flags;
    }
    std::vector<double> dev(n, 0.0);
    accumulate_deviation(fine, dev);
    if (coarse.size() == n) {
        accumulate_deviation(coarse, dev);
    }
    const double limit = static_cast<double>(options.threshold) * 255.0;
    std::size_t flagged = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (dev[i] > limit) {
            flags[i] = 1;
            ++flagged;
        }
    }
    if (flagged == n) {
        std::fill(flags.begin(), flags.end(), std::uint8_t{0});
    }
    return flags;
}

Image box_downsample(const Image& image, int factor) {
    if (factor <= 1 || image.empty()) {
        return image;
    }
    const int w = (image.width() + factor - 1) / factor;
    const int h = (image.height() + factor - 1) / factor;
    const int nc = image.channels();
    Image out(w, h, nc);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const int x1 = std::min(image.width(), (x + 1) * factor);
            const int y1 = std::min(image.height(), (y + 1) * factor);
            const double count = static_cast<double>((x1 - x * factor) * (y1 - y * factor));
            for (int c = 0; c < nc; ++c) {
                double acc = 0.0;
                for (int sy = y * factor; sy < y1; ++sy) {
                    for (int sx = x * factor; sx < x1; ++sx) {
                        acc += static_cast<double>(image.at(sx, sy, c));
                    }
                }
                out.at(x, y, c) = static_cast<std::uint8_t>(std::lround(acc / count));
            }
        }
    }
    return out;
}

}  // namespace alphashape::texturing
