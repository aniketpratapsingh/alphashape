#include "common/algorithm/mesh/transfer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include <Eigen/Core>

#include "base/utils/error.hpp"

namespace alphashape {
namespace {

/// Bilinear read at continuous pixel coordinates where (0,0) is the centre of
/// the top-left pixel; edges clamp.
void sample_bilinear(const Image& image, float x, float y, float* out) {
    const int w = image.width();
    const int h = image.height();
    const float fx = std::floor(x);
    const float fy = std::floor(y);
    const float tx = x - fx;
    const float ty = y - fy;
    const int x0 = std::clamp(static_cast<int>(fx), 0, w - 1);
    const int y0 = std::clamp(static_cast<int>(fy), 0, h - 1);
    const int x1 = std::clamp(static_cast<int>(fx) + 1, 0, w - 1);
    const int y1 = std::clamp(static_cast<int>(fy) + 1, 0, h - 1);
    for (int c = 0; c < image.channels(); ++c) {
        const float a = static_cast<float>(image.at(x0, y0, c));
        const float b = static_cast<float>(image.at(x1, y0, c));
        const float d = static_cast<float>(image.at(x0, y1, c));
        const float e = static_cast<float>(image.at(x1, y1, c));
        out[c] = (a * (1.0F - tx) + b * tx) * (1.0F - ty) + (d * (1.0F - tx) + e * tx) * ty;
    }
}

/// Barycentric weights (w0, w1, w2) of (px, py) in the triangle d[0..2].
Eigen::Vector3d barycentric(const Eigen::Vector2d* d, double det, double px, double py) {
    const double b1 =
        ((px - d[0].x()) * (d[2].y() - d[0].y()) - (d[2].x() - d[0].x()) * (py - d[0].y())) / det;
    const double b2 =
        ((d[1].x() - d[0].x()) * (py - d[0].y()) - (px - d[0].x()) * (d[1].y() - d[0].y())) / det;
    return Eigen::Vector3d(1.0 - b1 - b2, b1, b2);
}

}  // namespace

Image transfer_texture(const Mesh& destination_layout, const Mesh& source_layout,
                       const Image& source, int width, int height) {
    if (width <= 0 || height <= 0) {
        throw ValueError("transfer_texture: the output size must be positive");
    }
    if (source.empty()) {
        throw ValueError("transfer_texture: the source texture is empty");
    }
    const std::size_t faces = destination_layout.faces.size();
    if (destination_layout.uv_faces.size() != faces || source_layout.uv_faces.size() != faces ||
        source_layout.faces.size() != faces) {
        throw ValueError(
            "transfer_texture: both layouts need one uv_faces entry per face and the same face "
            "count");
    }
    auto check_pool = [](const Mesh& mesh) {
        for (const Eigen::Vector3i& uv : mesh.uv_faces) {
            for (int k = 0; k < 3; ++k) {
                if (uv[k] < 0 || static_cast<std::size_t>(uv[k]) >= mesh.uvs.size()) {
                    throw ValueError("transfer_texture: uv_faces index out of range of the pool");
                }
            }
        }
    };
    check_pool(destination_layout);
    check_pool(source_layout);

    const int channels = source.channels();
    Image out(width, height, channels);
    std::vector<std::uint8_t> covered(
        static_cast<std::size_t>(width) * static_cast<std::size_t>(height), 0);
    const float sw = static_cast<float>(source.width());
    const float sh = static_cast<float>(source.height());
    const double offsets[2] = {-0.25, 0.25};
    constexpr double kEps = 1e-9;

    for (std::size_t f = 0; f < faces; ++f) {
        Eigen::Vector2d d[3];
        Eigen::Vector2d s[3];
        for (int k = 0; k < 3; ++k) {
            const Eigen::Vector2f du =
                destination_layout.uvs[static_cast<std::size_t>(destination_layout.uv_faces[f][k])];
            const Eigen::Vector2f su =
                source_layout.uvs[static_cast<std::size_t>(source_layout.uv_faces[f][k])];
            d[k] = Eigen::Vector2d(static_cast<double>(du.x()) * width,
                                   static_cast<double>(du.y()) * height);
            s[k] = Eigen::Vector2d(static_cast<double>(su.x()), static_cast<double>(su.y()));
        }
        const double det = (d[1].x() - d[0].x()) * (d[2].y() - d[0].y()) -
                           (d[2].x() - d[0].x()) * (d[1].y() - d[0].y());
        if (std::abs(det) < 1e-12) {
            continue;  // degenerate in UV space: covers no texel
        }
        const double min_x = std::min({d[0].x(), d[1].x(), d[2].x()});
        const double max_x = std::max({d[0].x(), d[1].x(), d[2].x()});
        const double min_y = std::min({d[0].y(), d[1].y(), d[2].y()});
        const double max_y = std::max({d[0].y(), d[1].y(), d[2].y()});
        const int ix0 = std::max(0, static_cast<int>(std::floor(min_x - 0.5)));
        const int ix1 = std::min(width - 1, static_cast<int>(std::ceil(max_x - 0.5)));
        const int iy0 = std::max(0, static_cast<int>(std::floor(min_y - 0.5)));
        const int iy1 = std::min(height - 1, static_cast<int>(std::ceil(max_y - 0.5)));
        for (int ty = iy0; ty <= iy1; ++ty) {
            for (int tx = ix0; tx <= ix1; ++tx) {
                const double px = tx + 0.5;
                const double py = ty + 0.5;
                const Eigen::Vector3d b = barycentric(d, det, px, py);
                if (b.minCoeff() < -kEps) {
                    continue;
                }
                float acc[3] = {0.0F, 0.0F, 0.0F};
                for (const double oy : offsets) {
                    for (const double ox : offsets) {
                        // Box-filter subsample: shift the centre in the destination
                        // and carry the barycentrics over to the source triangle.
                        const Eigen::Vector3d c = barycentric(d, det, px + ox, py + oy);
                        const Eigen::Vector2d su = c.x() * s[0] + c.y() * s[1] + c.z() * s[2];
                        float rgb[3] = {0.0F, 0.0F, 0.0F};
                        sample_bilinear(source, static_cast<float>(su.x()) * sw - 0.5F,
                                        static_cast<float>(su.y()) * sh - 0.5F, rgb);
                        for (int ch = 0; ch < channels; ++ch) {
                            acc[ch] += rgb[ch];
                        }
                    }
                }
                for (int ch = 0; ch < channels; ++ch) {
                    const float value = std::clamp(acc[ch] * 0.25F, 0.0F, 255.0F);
                    out.at(tx, ty, ch) = static_cast<std::uint8_t>(std::lround(value));
                }
                covered[static_cast<std::size_t>(ty) * static_cast<std::size_t>(width) +
                        static_cast<std::size_t>(tx)] = 1;
            }
        }
    }

    // Gutter: grow covered texels outward a few passes.
    for (int pass = 0; pass < 4; ++pass) {
        std::vector<std::uint8_t> next = covered;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                                      static_cast<std::size_t>(x);
                if (covered[i] != 0) {
                    continue;
                }
                int sums[3] = {0, 0, 0};
                int n = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int nx = x + dx;
                        const int ny = y + dy;
                        if (nx < 0 || ny < 0 || nx >= width || ny >= height) {
                            continue;
                        }
                        const std::size_t j =
                            static_cast<std::size_t>(ny) * static_cast<std::size_t>(width) +
                            static_cast<std::size_t>(nx);
                        if (covered[j] == 0) {
                            continue;
                        }
                        for (int ch = 0; ch < channels; ++ch) {
                            sums[ch] += out.at(nx, ny, ch);
                        }
                        ++n;
                    }
                }
                if (n > 0) {
                    for (int ch = 0; ch < channels; ++ch) {
                        out.at(x, y, ch) = static_cast<std::uint8_t>((sums[ch] + n / 2) / n);
                    }
                    next[i] = 1;
                }
            }
        }
        covered.swap(next);
    }
    return out;
}

}  // namespace alphashape
