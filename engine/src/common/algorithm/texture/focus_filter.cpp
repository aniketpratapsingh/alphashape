#include "common/algorithm/texture/focus_filter.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "common/core/mask.hpp"

namespace alphashape::texturing {

bool FocusMap::sharp_at(double px, double py) const {
    if (sharp.empty() || source_width <= 0 || source_height <= 0) {
        return true;
    }
    const double fx = px / static_cast<double>(source_width) * static_cast<double>(width);
    const double fy = py / static_cast<double>(source_height) * static_cast<double>(height);
    const int x = static_cast<int>(std::floor(fx));
    const int y = static_cast<int>(std::floor(fy));
    if (x < 0 || y < 0 || x >= width || y >= height) {
        return true;
    }
    return sharp[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                 static_cast<std::size_t>(x)] != 0;
}

double FocusMap::defocused_fraction() const {
    if (sharp.empty()) {
        return 0.0;
    }
    std::size_t blurred = 0;
    for (std::uint8_t v : sharp) {
        if (v == 0) {
            ++blurred;
        }
    }
    return static_cast<double>(blurred) / static_cast<double>(sharp.size());
}

FocusMap compute_focus_map(const Image& image, const FocusOptions& options) {
    FocusMap map;
    if (image.empty() || image.width() <= 0 || image.height() <= 0) {
        return map;
    }
    map.source_width = image.width();
    map.source_height = image.height();

    const FloatImage full = image.to_luminance();
    const int long_side = std::max(image.width(), image.height());
    const int limit = std::max(options.working_long_side, 16);
    const int factor = std::max(1, (long_side + limit - 1) / limit);

    FloatImage work;
    if (factor == 1) {
        work = full;
    } else {
        const int w = std::max(1, image.width() / factor);
        const int h = std::max(1, image.height() / factor);
        work = FloatImage(w, h, 0.0F);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                double acc = 0.0;
                for (int dy = 0; dy < factor; ++dy) {
                    for (int dx = 0; dx < factor; ++dx) {
                        acc += static_cast<double>(full.at(x * factor + dx, y * factor + dy));
                    }
                }
                work.at(x, y) = static_cast<float>(acc / static_cast<double>(factor * factor));
            }
        }
    }

    const Mask mask = detect_defocus(work, options.defocus);
    map.width = mask.width;
    map.height = mask.height;
    map.sharp.assign(mask.data.size(), 0);
    for (std::size_t i = 0; i < mask.data.size(); ++i) {
        // GenerateMasks polarity: a set byte is a kept (sharp) pixel.
        map.sharp[i] = mask_byte_set(mask.data[i]) ? 255 : 0;
    }
    return map;
}

}  // namespace alphashape::texturing
