#include "common/algorithm/texture/resize.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/core/document.hpp"

namespace alphashape {
namespace texturing {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kLanczosRadius = 3.0;
constexpr std::int64_t kSizeMax = 16384;

double lanczos3(double x) {
    const double a = std::fabs(x);
    if (a >= kLanczosRadius) {
        return 0.0;
    }
    if (a < 1e-9) {
        return 1.0;
    }
    const double px = kPi * a;
    return kLanczosRadius * std::sin(px) * std::sin(px / kLanczosRadius) / (px * px);
}

/// The source taps feeding one output sample along one axis.
struct Taps {
    int first = 0;
    std::vector<float> weights;
};

/// Taps for every output sample of an axis resampled from `in` to `out` samples.
std::vector<Taps> make_taps(int in, int out) {
    const double scale = static_cast<double>(in) / static_cast<double>(out);
    // Stretch the kernel when reducing: that is the prefilter.
    const double stretch = std::max(1.0, scale);
    const double radius = kLanczosRadius * stretch;
    std::vector<Taps> all(static_cast<std::size_t>(out));
    for (int o = 0; o < out; ++o) {
        const double centre = (static_cast<double>(o) + 0.5) * scale - 0.5;
        const int lo = static_cast<int>(std::ceil(centre - radius));
        const int hi = static_cast<int>(std::floor(centre + radius));
        Taps& taps = all[static_cast<std::size_t>(o)];
        taps.first = lo;
        double sum = 0.0;
        std::vector<double> w;
        w.reserve(static_cast<std::size_t>(hi - lo + 1));
        for (int i = lo; i <= hi; ++i) {
            const double v = lanczos3((static_cast<double>(i) - centre) / stretch);
            w.push_back(v);
            sum += v;
        }
        if (std::fabs(sum) < 1e-12) {
            // Degenerate (cannot happen for Lanczos): fall back to the nearest tap.
            taps.first = std::min(std::max(static_cast<int>(std::lround(centre)), 0), in - 1);
            taps.weights.assign(1, 1.0F);
            continue;
        }
        taps.weights.reserve(w.size());
        for (double v : w) {
            taps.weights.push_back(static_cast<float>(v / sum));
        }
    }
    return all;
}

}  // namespace

Image resize_lanczos(const Image& source, int width, int height) {
    if (source.empty()) {
        throw ValueError("resize_lanczos: the source image is empty");
    }
    if (width <= 0 || height <= 0) {
        throw ValueError("resize_lanczos: the target size must be positive");
    }
    const int in_w = source.width();
    const int in_h = source.height();
    const int ch = source.channels();
    if (width == in_w && height == in_h) {
        return source;
    }

    const std::vector<Taps> xt = make_taps(in_w, width);
    const std::vector<Taps> yt = make_taps(in_h, height);
    const std::size_t cn = static_cast<std::size_t>(ch);

    // Horizontal pass: width x in_h floats, edge-clamped.
    std::vector<float> mid(static_cast<std::size_t>(width) * static_cast<std::size_t>(in_h) * cn);
    for (int y = 0; y < in_h; ++y) {
        const std::uint8_t* row = source.data() + static_cast<std::size_t>(y) *
                                                      static_cast<std::size_t>(in_w) * cn;
        for (int x = 0; x < width; ++x) {
            const Taps& t = xt[static_cast<std::size_t>(x)];
            float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            for (std::size_t k = 0; k < t.weights.size(); ++k) {
                const int sx = std::min(std::max(t.first + static_cast<int>(k), 0), in_w - 1);
                for (std::size_t c = 0; c < cn; ++c) {
                    acc[c] += t.weights[k] * static_cast<float>(row[static_cast<std::size_t>(sx) * cn + c]);
                }
            }
            float* dst = &mid[(static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                               static_cast<std::size_t>(x)) * cn];
            for (std::size_t c = 0; c < cn; ++c) {
                dst[c] = acc[c];
            }
        }
    }

    // Vertical pass, rounding and clamping to 8 bit.
    Image out(width, height, ch);
    for (int y = 0; y < height; ++y) {
        const Taps& t = yt[static_cast<std::size_t>(y)];
        for (int x = 0; x < width; ++x) {
            float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            for (std::size_t k = 0; k < t.weights.size(); ++k) {
                const int sy = std::min(std::max(t.first + static_cast<int>(k), 0), in_h - 1);
                const float* src = &mid[(static_cast<std::size_t>(sy) * static_cast<std::size_t>(width) +
                                         static_cast<std::size_t>(x)) * cn];
                for (std::size_t c = 0; c < cn; ++c) {
                    acc[c] += t.weights[k] * src[c];
                }
            }
            for (int c = 0; c < ch; ++c) {
                const float v = std::min(std::max(acc[c] + 0.5F, 0.0F), 255.0F);
                out.at(x, y, c) = static_cast<std::uint8_t>(v);
            }
        }
    }
    return out;
}

}  // namespace texturing

// -- ResizeTexture ------------------------------------------------------------

void ResizeTextureTask::declare_params(Params& params) const {
    params.declare({"width", ParamType::Int, std::int64_t{0},
                    "Target page width in pixels (1 to 16384). 0 keeps each page's width."});
    params.declare({"height", ParamType::Int, std::int64_t{0},
                    "Target page height in pixels (1 to 16384). 0 keeps each page's height."});
    params.declare({"page", ParamType::Int, std::int64_t{-1},
                    "Page to resize, or -1 for every page."});
}

std::vector<Stage> ResizeTextureTask::stages() const {
    return {Stage{"resize", 0}};
}

void ResizeTextureTask::apply(Document& document, Params& params, const Progress& progress) {
    const std::int64_t width = params.get_int("width");
    const std::int64_t height = params.get_int("height");
    const std::int64_t page = params.get_int("page");
    if (width < 0 || width > texturing::kSizeMax || height < 0 || height > texturing::kSizeMax) {
        throw ValueError("ResizeTexture: width and height must be within [0, 16384]");
    }
    if (width == 0 && height == 0) {
        throw ValueError("ResizeTexture: give a width, a height or both");
    }
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("ResizeTexture needs an active chunk");
    }
    const std::vector<Image>& current = static_cast<const Chunk*>(chunk)->model_textures();
    if (current.empty()) {
        throw ValueError("ResizeTexture: the model has no texture; run BuildTexture first");
    }
    const std::int64_t count = static_cast<std::int64_t>(current.size());
    if (page < -1 || page >= count) {
        throw ValueError("ResizeTexture: page " + std::to_string(page) + " is out of range (the model has " +
                         std::to_string(count) + " pages)");
    }

    progress.update("resize", 0.0);
    std::vector<std::pair<std::size_t, Image>> resized;
    for (std::int64_t p = 0; p < count; ++p) {
        if (page >= 0 && p != page) {
            continue;
        }
        const Image& src = current[static_cast<std::size_t>(p)];
        if (src.empty()) {
            throw ValueError("ResizeTexture: page " + std::to_string(p) + " is empty");
        }
        const int w = width > 0 ? static_cast<int>(width) : src.width();
        const int h = height > 0 ? static_cast<int>(height) : src.height();
        resized.emplace_back(static_cast<std::size_t>(p), texturing::resize_lanczos(src, w, h));
        progress.update("resize", static_cast<double>(p + 1) / static_cast<double>(count));
    }
    // Commit only after every page succeeded.
    std::vector<Image>& pages = chunk->model_textures();
    for (auto& entry : resized) {
        pages[entry.first] = std::move(entry.second);
    }
    progress.update("resize", 1.0);

    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "ResizeTexture: " << resized.size() << " page(s) resized";
    }
}

}  // namespace alphashape
