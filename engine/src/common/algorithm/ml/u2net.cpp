#include "common/algorithm/ml/u2net.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"

namespace alphashape::ml {

namespace {

constexpr std::array<float, 3> kMean = {0.485F, 0.456F, 0.406F};
constexpr std::array<float, 3> kStd = {0.229F, 0.224F, 0.225F};

std::size_t to_size(int value) { return static_cast<std::size_t>(value); }

std::size_t plane_size(int width, int height) { return to_size(width) * to_size(height); }

struct Tap {
    int i0 = 0;
    int i1 = 0;
    float w1 = 0.0F;
};

/// Source taps of every destination index along one axis.
std::vector<Tap> make_taps(int src_n, int dst_n) {
    std::vector<Tap> taps(to_size(dst_n));
    const double scale = static_cast<double>(src_n) / static_cast<double>(dst_n);
    for (int d = 0; d < dst_n; ++d) {
        double pos = (static_cast<double>(d) + 0.5) * scale - 0.5;
        pos = std::clamp(pos, 0.0, static_cast<double>(src_n - 1));
        const int i0 = static_cast<int>(std::floor(pos));
        Tap& tap = taps[to_size(d)];
        tap.i0 = i0;
        tap.i1 = std::min(i0 + 1, src_n - 1);
        tap.w1 = static_cast<float>(pos - static_cast<double>(i0));
    }
    return taps;
}

}  // namespace

std::vector<float> resize_plane_bilinear(const std::vector<float>& src, int src_width,
                                         int src_height, int dst_width, int dst_height) {
    if (src_width <= 0 || src_height <= 0 || dst_width <= 0 || dst_height <= 0) {
        throw ValueError("u2net: resize sizes must be positive");
    }
    if (src.size() != plane_size(src_width, src_height)) {
        throw ValueError("u2net: resize source does not match its size");
    }
    const std::vector<Tap> xs = make_taps(src_width, dst_width);
    const std::vector<Tap> ys = make_taps(src_height, dst_height);
    std::vector<float> dst(plane_size(dst_width, dst_height));
    for (int y = 0; y < dst_height; ++y) {
        const Tap& ty = ys[to_size(y)];
        const float* row0 = src.data() + to_size(ty.i0) * to_size(src_width);
        const float* row1 = src.data() + to_size(ty.i1) * to_size(src_width);
        float* out = dst.data() + to_size(y) * to_size(dst_width);
        for (int x = 0; x < dst_width; ++x) {
            const Tap& tx = xs[to_size(x)];
            const float top = row0[tx.i0] + (row0[tx.i1] - row0[tx.i0]) * tx.w1;
            const float bottom = row1[tx.i0] + (row1[tx.i1] - row1[tx.i0]) * tx.w1;
            out[x] = top + (bottom - top) * ty.w1;
        }
    }
    return dst;
}

std::vector<float> u2net_preprocess(const Image& rgb, int width, int height) {
    if (rgb.empty()) {
        throw ValueError("u2net: the image is empty");
    }
    if (rgb.channels() != 1 && rgb.channels() != 3) {
        throw ValueError("u2net: the image must have 1 or 3 channels");
    }
    if (width <= 0 || height <= 0) {
        throw ValueError("u2net: the model input size must be positive");
    }
    const int sw = rgb.width();
    const int sh = rgb.height();
    const std::size_t plane = plane_size(width, height);
    std::vector<float> tensor(3 * plane);
    std::vector<float> channel(plane_size(sw, sh));
    for (int c = 0; c < 3; ++c) {
        const int source_channel = rgb.channels() == 1 ? 0 : c;
        for (int y = 0; y < sh; ++y) {
            for (int x = 0; x < sw; ++x) {
                channel[to_size(y) * to_size(sw) + to_size(x)] =
                    static_cast<float>(rgb.at(x, y, source_channel)) / 255.0F;
            }
        }
        const std::vector<float> resized = resize_plane_bilinear(channel, sw, sh, width, height);
        const float mean = kMean[to_size(c)];
        const float std_dev = kStd[to_size(c)];
        float* out = tensor.data() + to_size(c) * plane;
        for (std::size_t i = 0; i < plane; ++i) {
            out[i] = (resized[i] - mean) / std_dev;
        }
    }
    return tensor;
}

std::vector<float> u2net_postprocess(const std::vector<float>& raw, int model_width,
                                     int model_height, int width, int height,
                                     bool* applied_sigmoid) {
    if (model_width <= 0 || model_height <= 0 ||
        raw.size() != plane_size(model_width, model_height)) {
        throw ValueError("u2net: the model output does not match its declared size");
    }
    bool logits = false;
    for (const float value : raw) {
        if (!(value >= 0.0F && value <= 1.0F)) {
            logits = true;
            break;
        }
    }
    std::vector<float> map = raw;
    if (logits) {
        for (float& value : map) {
            value = 1.0F / (1.0F + std::exp(-value));
        }
        log(LogLevel::Info) << "u2net: the model output left [0,1]; applied a sigmoid";
    }
    if (applied_sigmoid != nullptr) {
        *applied_sigmoid = logits;
    }
    std::vector<float> out = resize_plane_bilinear(map, model_width, model_height, width, height);
    for (float& value : out) {
        value = std::clamp(value, 0.0F, 1.0F);
    }
    return out;
}

std::vector<float> saliency(const Image& rgb, OnnxSession& session, int /*threads*/) {
    if (session.input_shapes().empty() || session.output_shapes().empty()) {
        throw ValueError("u2net: the model has no input or output");
    }
    const std::vector<std::int64_t>& declared = session.input_shapes().front();
    if (declared.size() != 4 || (declared[1] != 3 && declared[1] != -1)) {
        throw ValueError("u2net: the model input must be [1,3,H,W]");
    }
    const auto dimension = [](std::int64_t value) {
        return value > 0 ? static_cast<int>(value) : kU2NetDefaultSize;
    };
    const int mh = dimension(declared[2]);
    const int mw = dimension(declared[3]);

    const std::vector<float> input = u2net_preprocess(rgb, mw, mh);
    const std::vector<std::int64_t> shape = {1, 3, mh, mw};
    const std::vector<OnnxTensor> outputs = session.run(input.data(), shape);
    if (outputs.empty()) {
        throw ValueError("u2net: the model returned no output");
    }
    const OnnxTensor& out = outputs.front();
    if (out.shape.size() < 2) {
        throw ValueError("u2net: the model output must have at least 2 dimensions");
    }
    const int out_h = static_cast<int>(out.shape[out.shape.size() - 2]);
    const int out_w = static_cast<int>(out.shape[out.shape.size() - 1]);
    return u2net_postprocess(out.data, out_w, out_h, rgb.width(), rgb.height());
}

}  // namespace alphashape::ml
