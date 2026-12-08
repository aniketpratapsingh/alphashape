// Texture delighting. See delighting.hpp.

#include "common/algorithm/texture/delighting.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Geometry>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/texture/page_layout.hpp"
#include "common/algorithm/texture/texture_types.hpp"
#include "common/core/document.hpp"

namespace alphashape {
namespace texturing {
namespace {

using Basis = std::array<double, 9>;
using Mat9 = Eigen::Matrix<double, 9, 9>;
using Vec9 = Eigen::Matrix<double, 9, 1>;

constexpr int kDx[4] = {-1, 1, 0, 0};
constexpr int kDy[4] = {0, 0, -1, 1};
constexpr std::int64_t kSizeMax = 16384;
/// cos(25 degrees): across a boundary the normals must stay closer than this to
/// count as "no geometric edge here".
constexpr double kEdgeCos = 0.9063;
constexpr std::size_t kSampleBudget = 200000;

std::size_t index_of(int x, int y, int width) {
    return static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x);
}

/// The nine second-order terms as a polynomial basis of the unit normal. The
/// span equals that of the real spherical harmonics up to order 2.
Basis sh_basis(const Eigen::Vector3d& n) {
    const double x = n.x();
    const double y = n.y();
    const double z = n.z();
    return {1.0, y, z, x, x * y, y * z, 3.0 * z * z - 1.0, x * z, x * x - y * y};
}

double dot_basis(const Basis& b, const Vec9& c) {
    double sum = 0.0;
    for (std::size_t k = 0; k < 9; ++k) {
        sum += b[k] * c[static_cast<Eigen::Index>(k)];
    }
    return sum;
}

/// ln(v / 255) for 8-bit v, with v = 0 taken as 1 so the logarithm is finite.
const std::array<double, 256>& log_table() {
    static const std::array<double, 256> table = [] {
        std::array<double, 256> t{};
        for (int v = 0; v < 256; ++v) {
            t[static_cast<std::size_t>(v)] = std::log(static_cast<double>(std::max(v, 1)) / 255.0);
        }
        return t;
    }();
    return table;
}

std::uint8_t to_byte(double v) {
    return static_cast<std::uint8_t>(std::min(255.0, std::max(0.0, std::floor(v + 0.5))));
}

/// Grow `mask` (1 = set) outward by `rings` four-neighbour rings. Texels with a
/// zero in `allowed` (when given) never become set.
void grow(std::vector<std::uint8_t>& mask, int w, int h, int rings,
          const std::vector<std::uint8_t>* allowed) {
    for (int ring = 0; ring < rings; ++ring) {
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const std::size_t i = index_of(x, y, w);
                if (mask[i] != 0) {
                    continue;
                }
                if (allowed != nullptr && (*allowed)[i] == 0) {
                    continue;
                }
                for (int k = 0; k < 4; ++k) {
                    const int nx = x + kDx[k];
                    const int ny = y + kDy[k];
                    if (nx < 0 || nx >= w || ny < 0 || ny >= h) {
                        continue;
                    }
                    if (mask[index_of(nx, ny, w)] == 1) {
                        mask[i] = 2;  // set this ring, not yet a source for the next texel
                        break;
                    }
                }
            }
        }
        for (std::uint8_t& m : mask) {
            if (m == 2) {
                m = 1;
            }
        }
    }
}

Eigen::Vector3d normal_at(const Image& normals, std::size_t texel) {
    return dequantise_normal(normals.data() + texel * 3);
}

/// Area-weighted vertex normals, normalised.
std::vector<Eigen::Vector3d> vertex_normals(const Mesh& mesh) {
    std::vector<Eigen::Vector3d> normals(mesh.vertices.size(), Eigen::Vector3d::Zero());
    for (const Eigen::Vector3i& f : mesh.faces) {
        const Eigen::Vector3d& a = mesh.vertices[static_cast<std::size_t>(f[0])];
        const Eigen::Vector3d& b = mesh.vertices[static_cast<std::size_t>(f[1])];
        const Eigen::Vector3d& c = mesh.vertices[static_cast<std::size_t>(f[2])];
        const Eigen::Vector3d n = (b - a).cross(c - a);
        for (int k = 0; k < 3; ++k) {
            normals[static_cast<std::size_t>(f[k])] += n;
        }
    }
    for (Eigen::Vector3d& n : normals) {
        const double len = n.norm();
        if (len > 0.0) {
            n /= len;
        }
    }
    return normals;
}

/// Per page, per component state of the shadow pass.
struct Component {
    std::size_t candidates = 0;
    std::size_t boundary = 0;
    std::size_t edge_pairs = 0;
    std::size_t ring_n = 0;
    std::size_t inner_n = 0;
    double ring_sum[3] = {0.0, 0.0, 0.0};
    double inner_sum[3] = {0.0, 0.0, 0.0};
    double ring_mean[3] = {0.0, 0.0, 0.0};
    double gain[3] = {0.0, 0.0, 0.0};
    bool accepted = false;
};

struct Fit {
    Vec9 coeff = Vec9::Zero();
    double mean = 1.0;   ///< mean fitted shading over the samples
    double level = 1.0;  ///< robust albedo-times-light level after the division
    bool ok = false;
};

/// Fit the shading model on a regular subsample of the covered texels.
Fit fit_shading(const Image& texture, const Image& normals, const std::vector<std::uint8_t>& covered,
                int color_channels, int iterations) {
    const int w = texture.width();
    const int h = texture.height();
    std::size_t covered_count = 0;
    for (std::uint8_t c : covered) {
        covered_count += c != 0 ? 1U : 0U;
    }
    Fit fit;
    if (covered_count == 0) {
        return fit;
    }
    const int stride = std::max(
        1, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(covered_count) /
                                                static_cast<double>(kSampleBudget)))));
    std::vector<Basis> basis;
    std::vector<double> lum;
    for (int y = 0; y < h; y += stride) {
        for (int x = 0; x < w; x += stride) {
            const std::size_t i = index_of(x, y, w);
            if (covered[i] == 0) {
                continue;
            }
            double sum = 0.0;
            for (int c = 0; c < color_channels; ++c) {
                sum += static_cast<double>(texture.at(x, y, c));
            }
            lum.push_back(sum / static_cast<double>(color_channels));
            basis.push_back(sh_basis(normal_at(normals, i)));
        }
    }
    const std::size_t n = lum.size();
    if (n < 9) {
        return fit;
    }

    std::vector<double> weight(n, 1.0);
    Vec9 coeff = Vec9::Zero();
    for (int round = 0; round < std::max(1, iterations); ++round) {
        Mat9 a = Mat9::Zero();
        Vec9 rhs = Vec9::Zero();
        for (std::size_t s = 0; s < n; ++s) {
            Vec9 b;
            for (std::size_t k = 0; k < 9; ++k) {
                b[static_cast<Eigen::Index>(k)] = basis[s][k];
            }
            a += weight[s] * (b * b.transpose());
            rhs += weight[s] * lum[s] * b;
        }
        const double ridge = 1e-6 * a.trace() / 9.0 + 1e-9;
        a += ridge * Mat9::Identity();
        coeff = a.ldlt().solve(rhs);

        double change = 0.0;
        for (std::size_t s = 0; s < n; ++s) {
            const double pred = std::max(dot_basis(basis[s], coeff), 1.0);
            const double lr = std::log(std::max(lum[s], 1.0) / pred) / 0.2;
            const double updated = 1.0 / (1.0 + lr * lr * lr * lr);
            change += std::fabs(updated - weight[s]);
            weight[s] = updated;
        }
        if (change / static_cast<double>(n) < 1e-5) {
            break;
        }
    }

    double mean = 0.0;
    for (std::size_t s = 0; s < n; ++s) {
        mean += std::max(dot_basis(basis[s], coeff), 1.0);
    }
    mean /= static_cast<double>(n);
    double level_sum = 0.0;
    double level_weight = 0.0;
    for (std::size_t s = 0; s < n; ++s) {
        const double shade = std::min(5.0, std::max(0.2, std::max(dot_basis(basis[s], coeff), 1.0) / mean));
        level_sum += weight[s] * lum[s] / shade;
        level_weight += weight[s];
    }
    fit.coeff = coeff;
    fit.mean = mean;
    fit.level = level_weight > 1e-9 ? level_sum / level_weight : mean;
    fit.ok = mean > 1e-6 && fit.level > 1e-6;
    return fit;
}

/// Steps 3 and 4 on the shading-corrected page `image` (modified in place).
void matte_shadows(Image& image, const Image& normals, const std::vector<std::uint8_t>& covered,
                   int color_channels, double level, const DelightOptions& options) {
    const int w = image.width();
    const int h = image.height();
    const std::size_t total = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    const std::array<double, 256>& lg = log_table();

    // Candidates: covered texels far below the lit level.
    std::vector<std::uint8_t> cand(total, 0);
    std::size_t cand_count = 0;
    const double cutoff = level * options.shadow_ratio;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const std::size_t i = index_of(x, y, w);
            if (covered[i] == 0) {
                continue;
            }
            double sum = 0.0;
            for (int c = 0; c < color_channels; ++c) {
                sum += static_cast<double>(image.at(x, y, c));
            }
            if (sum / static_cast<double>(color_channels) < cutoff) {
                cand[i] = 1;
                ++cand_count;
            }
        }
    }
    if (cand_count < static_cast<std::size_t>(std::max(1, options.min_shadow_texels))) {
        return;
    }

    // Shadow domain: candidates widened by the penumbra band.
    std::vector<std::uint8_t> omega = cand;
    grow(omega, w, h, std::max(0, options.penumbra_px), &covered);

    // Label connected groups of the domain.
    std::vector<std::uint32_t> label(total, 0);
    std::uint32_t groups = 0;
    {
        std::vector<std::size_t> stack;
        for (std::size_t seed = 0; seed < total; ++seed) {
            if (omega[seed] == 0 || label[seed] != 0) {
                continue;
            }
            ++groups;
            label[seed] = groups;
            stack.push_back(seed);
            while (!stack.empty()) {
                const std::size_t cur = stack.back();
                stack.pop_back();
                const int cx = static_cast<int>(cur % static_cast<std::size_t>(w));
                const int cy = static_cast<int>(cur / static_cast<std::size_t>(w));
                for (int k = 0; k < 4; ++k) {
                    const int nx = cx + kDx[k];
                    const int ny = cy + kDy[k];
                    if (nx < 0 || nx >= w || ny < 0 || ny >= h) {
                        continue;
                    }
                    const std::size_t j = index_of(nx, ny, w);
                    if (omega[j] != 0 && label[j] == 0) {
                        label[j] = groups;
                        stack.push_back(j);
                    }
                }
            }
        }
    }
    std::vector<Component> comps(static_cast<std::size_t>(groups) + 1);

    // Boundary statistics: how many candidate/non-candidate pairs straddle a
    // geometric edge.
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const std::size_t i = index_of(x, y, w);
            if (cand[i] == 0) {
                continue;
            }
            Component& comp = comps[label[i]];
            ++comp.candidates;
            for (int k = 0; k < 4; ++k) {
                const int nx = x + kDx[k];
                const int ny = y + kDy[k];
                if (nx < 0 || nx >= w || ny < 0 || ny >= h) {
                    continue;
                }
                const std::size_t j = index_of(nx, ny, w);
                if (covered[j] == 0 || cand[j] != 0) {
                    continue;
                }
                ++comp.boundary;
                if (normal_at(normals, i).dot(normal_at(normals, j)) < kEdgeCos) {
                    ++comp.edge_pairs;
                }
            }
        }
    }
    bool any = false;
    for (std::size_t g = 1; g < comps.size(); ++g) {
        Component& comp = comps[g];
        comp.accepted = comp.candidates >= static_cast<std::size_t>(std::max(1, options.min_shadow_texels)) &&
                        !(comp.boundary > 0 && comp.edge_pairs * 2 > comp.boundary);
        any = any || comp.accepted;
    }
    if (!any) {
        return;
    }
    for (std::size_t i = 0; i < total; ++i) {
        if (label[i] != 0 && !comps[label[i]].accepted) {
            omega[i] = 0;
            label[i] = 0;
        }
    }

    // Lit ring: three rings of covered texels outside the domain take the label
    // of the group they touch.
    {
        std::vector<std::size_t> frontier;
        for (std::size_t i = 0; i < total; ++i) {
            if (omega[i] == 0) {
                continue;
            }
            const int x = static_cast<int>(i % static_cast<std::size_t>(w));
            const int y = static_cast<int>(i / static_cast<std::size_t>(w));
            for (int k = 0; k < 4; ++k) {
                const int nx = x + kDx[k];
                const int ny = y + kDy[k];
                if (nx < 0 || nx >= w || ny < 0 || ny >= h) {
                    continue;
                }
                const std::size_t j = index_of(nx, ny, w);
                if (covered[j] != 0 && label[j] == 0) {
                    frontier.push_back(i);
                    break;
                }
            }
        }
        for (int ring = 0; ring < 3 && !frontier.empty(); ++ring) {
            std::vector<std::size_t> next;
            for (std::size_t i : frontier) {
                const int x = static_cast<int>(i % static_cast<std::size_t>(w));
                const int y = static_cast<int>(i / static_cast<std::size_t>(w));
                for (int k = 0; k < 4; ++k) {
                    const int nx = x + kDx[k];
                    const int ny = y + kDy[k];
                    if (nx < 0 || nx >= w || ny < 0 || ny >= h) {
                        continue;
                    }
                    const std::size_t j = index_of(nx, ny, w);
                    if (covered[j] != 0 && label[j] == 0) {
                        label[j] = label[i];
                        next.push_back(j);
                    }
                }
            }
            frontier = std::move(next);
        }
    }

    // Interior of the candidates: erosion by the penumbra band.
    std::vector<std::uint8_t> inner(total, 0);
    {
        std::vector<std::uint8_t> outside(total, 0);
        for (std::size_t i = 0; i < total; ++i) {
            outside[i] = cand[i] == 0 ? 1 : 0;
        }
        grow(outside, w, h, std::max(0, options.penumbra_px), nullptr);
        for (std::size_t i = 0; i < total; ++i) {
            inner[i] = (cand[i] != 0 && outside[i] == 0 && omega[i] != 0) ? 1 : 0;
        }
    }

    // Per group, per channel: mean log level of the lit ring and of the interior.
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const std::size_t i = index_of(x, y, w);
            if (label[i] == 0) {
                continue;
            }
            Component& comp = comps[label[i]];
            if (omega[i] == 0) {
                ++comp.ring_n;
                for (int c = 0; c < color_channels; ++c) {
                    comp.ring_sum[c] += lg[image.at(x, y, c)];
                }
            } else if (inner[i] != 0) {
                ++comp.inner_n;
                for (int c = 0; c < color_channels; ++c) {
                    comp.inner_sum[c] += lg[image.at(x, y, c)];
                }
            }
        }
    }
    any = false;
    for (std::size_t g = 1; g < comps.size(); ++g) {
        Component& comp = comps[g];
        if (!comp.accepted) {
            continue;
        }
        if (comp.ring_n == 0) {
            comp.accepted = false;
            continue;
        }
        double mean_gain = 0.0;
        for (int c = 0; c < color_channels; ++c) {
            comp.ring_mean[c] = comp.ring_sum[c] / static_cast<double>(comp.ring_n);
            if (comp.inner_n > 0) {
                comp.gain[c] = comp.ring_mean[c] - comp.inner_sum[c] / static_cast<double>(comp.inner_n);
            }
            mean_gain += comp.gain[c] / static_cast<double>(color_channels);
        }
        if (comp.inner_n > 0) {
            // A shadow darkens every channel by about the same factor; a painted
            // patch of another colour does not.
            bool uniform = true;
            for (int c = 0; c < color_channels; ++c) {
                uniform = uniform && std::fabs(comp.gain[c] - mean_gain) <= 0.25;
            }
            comp.accepted = uniform && mean_gain > 0.12;
        }
        any = any || comp.accepted;
    }
    if (!any) {
        return;
    }
    std::vector<std::size_t> domain;
    for (std::size_t i = 0; i < total; ++i) {
        if (omega[i] != 0 && !comps[label[i]].accepted) {
            omega[i] = 0;
        }
        if (omega[i] != 0) {
            domain.push_back(i);
        }
    }

    // Poisson solve per channel in the log domain.
    std::vector<float> u(total, 0.0F);
    for (int c = 0; c < color_channels; ++c) {
        for (std::size_t i : domain) {
            const Component& comp = comps[label[i]];
            const int x = static_cast<int>(i % static_cast<std::size_t>(w));
            const int y = static_cast<int>(i / static_cast<std::size_t>(w));
            const double start =
                inner[i] != 0 ? lg[image.at(x, y, c)] + comp.gain[c] : comp.ring_mean[c];
            u[i] = static_cast<float>(start);
        }
        for (int sweep = 0; sweep < std::max(1, options.iterations); ++sweep) {
            double biggest = 0.0;
            for (std::size_t i : domain) {
                const int x = static_cast<int>(i % static_cast<std::size_t>(w));
                const int y = static_cast<int>(i / static_cast<std::size_t>(w));
                double sum = 0.0;
                int count = 0;
                for (int k = 0; k < 4; ++k) {
                    const int nx = x + kDx[k];
                    const int ny = y + kDy[k];
                    if (nx < 0 || nx >= w || ny < 0 || ny >= h) {
                        continue;
                    }
                    const std::size_t j = index_of(nx, ny, w);
                    if (covered[j] == 0) {
                        continue;
                    }
                    ++count;
                    if (omega[j] != 0) {
                        sum += static_cast<double>(u[j]);
                        if (inner[i] != 0 && inner[j] != 0) {
                            sum += lg[image.at(x, y, c)] - lg[image.at(nx, ny, c)];
                        }
                    } else {
                        sum += lg[image.at(nx, ny, c)];
                    }
                }
                if (count == 0) {
                    continue;
                }
                const double target = sum / static_cast<double>(count);
                const double old = static_cast<double>(u[i]);
                const double step = 1.5 * (target - old);
                u[i] = static_cast<float>(old + step);
                biggest = std::max(biggest, std::fabs(step));
            }
            if (biggest < 5e-4) {
                break;
            }
        }
        for (std::size_t i : domain) {
            const int x = static_cast<int>(i % static_cast<std::size_t>(w));
            const int y = static_cast<int>(i / static_cast<std::size_t>(w));
            image.at(x, y, c) = to_byte(255.0 * std::exp(static_cast<double>(u[i])));
        }
    }
}

}  // namespace

Image bake_world_normal_page(const Mesh& mesh, int page, int width, int height, int gutter_px,
                             std::vector<std::uint8_t>& covered) {
    if (mesh.empty() || mesh.uv_faces.size() != mesh.faces.size()) {
        throw ValueError("RemoveLighting: the mesh needs a UV layout");
    }
    if (width < 1 || height < 1) {
        throw ValueError("RemoveLighting: page size must be positive");
    }
    const std::vector<Eigen::Vector3d> smooth = vertex_normals(mesh);
    Image normals(width, height, 3);
    covered.assign(static_cast<std::size_t>(width) * static_cast<std::size_t>(height), 0);
    for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
        const int face_page = mesh.uv_page.empty() ? 0 : mesh.uv_page[f];
        if (face_page != page) {
            continue;
        }
        Eigen::Vector2d p[3];
        Eigen::Vector3d n[3];
        for (int k = 0; k < 3; ++k) {
            const Eigen::Vector2f& uv = mesh.uvs[static_cast<std::size_t>(mesh.uv_faces[f][k])];
            p[k] = Eigen::Vector2d(static_cast<double>(uv.x()) * static_cast<double>(width),
                                   static_cast<double>(uv.y()) * static_cast<double>(height));
            n[k] = smooth[static_cast<std::size_t>(mesh.faces[f][k])];
        }
        const double area = (p[1].x() - p[0].x()) * (p[2].y() - p[0].y()) -
                            (p[2].x() - p[0].x()) * (p[1].y() - p[0].y());
        if (std::fabs(area) < 1e-12) {
            continue;
        }
        const int x0 = std::max(0, static_cast<int>(std::floor(std::min({p[0].x(), p[1].x(), p[2].x()}))));
        const int x1 = std::min(width - 1, static_cast<int>(std::ceil(std::max({p[0].x(), p[1].x(), p[2].x()}))));
        const int y0 = std::max(0, static_cast<int>(std::floor(std::min({p[0].y(), p[1].y(), p[2].y()}))));
        const int y1 = std::min(height - 1, static_cast<int>(std::ceil(std::max({p[0].y(), p[1].y(), p[2].y()}))));
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                const std::size_t i = index_of(x, y, width);
                if (covered[i] != 0) {
                    continue;
                }
                const double cx = static_cast<double>(x) + 0.5;
                const double cy = static_cast<double>(y) + 0.5;
                const double w1 = ((cx - p[0].x()) * (p[2].y() - p[0].y()) -
                                   (p[2].x() - p[0].x()) * (cy - p[0].y())) / area;
                const double w2 = ((p[1].x() - p[0].x()) * (cy - p[0].y()) -
                                   (cx - p[0].x()) * (p[1].y() - p[0].y())) / area;
                const double w0 = 1.0 - w1 - w2;
                constexpr double kEps = -1e-9;
                if (w0 < kEps || w1 < kEps || w2 < kEps) {
                    continue;
                }
                Eigen::Vector3d normal = n[0] * w0 + n[1] * w1 + n[2] * w2;
                const double len = normal.norm();
                if (len < 1e-12) {
                    continue;
                }
                normal /= len;
                const std::array<std::uint8_t, 3> q = quantise_normal(normal);
                for (int c = 0; c < 3; ++c) {
                    normals.at(x, y, c) = q[static_cast<std::size_t>(c)];
                }
                covered[i] = 1;
            }
        }
    }
    // Gutter: texels near a chart take the nearest normal, so a filtered texel at
    // a chart edge is corrected like the chart it belongs to.
    for (int ring = 0; ring < gutter_px; ++ring) {
        const std::vector<std::uint8_t> before = covered;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const std::size_t i = index_of(x, y, width);
                if (before[i] != 0) {
                    continue;
                }
                for (int k = 0; k < 4; ++k) {
                    const int nx = x + kDx[k];
                    const int ny = y + kDy[k];
                    if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
                        continue;
                    }
                    if (before[index_of(nx, ny, width)] == 0) {
                        continue;
                    }
                    for (int c = 0; c < 3; ++c) {
                        normals.at(x, y, c) = normals.at(nx, ny, c);
                    }
                    covered[i] = 1;
                    break;
                }
            }
        }
    }
    return normals;
}

Image remove_lighting_page(const Image& texture, const Image& normals,
                           const std::vector<std::uint8_t>& covered, const DelightOptions& options) {
    if (texture.empty()) {
        throw ValueError("RemoveLighting: the texture page is empty");
    }
    if (!(options.strength >= 0.0 && options.strength <= 1.0)) {
        throw ValueError("RemoveLighting: strength must be between 0 and 1");
    }
    if (options.iterations < 1) {
        throw ValueError("RemoveLighting: iterations must be at least 1");
    }
    if (normals.width() != texture.width() || normals.height() != texture.height() ||
        normals.channels() != 3 ||
        covered.size() != static_cast<std::size_t>(texture.width()) * static_cast<std::size_t>(texture.height())) {
        throw ValueError("RemoveLighting: the normal page does not match the texture page");
    }
    if (options.strength == 0.0) {
        return texture;
    }
    const int w = texture.width();
    const int h = texture.height();
    const int channels = texture.channels();
    const int color_channels = std::min(channels, 3);

    const Fit fit = fit_shading(texture, normals, covered, color_channels, options.iterations);
    if (!fit.ok) {
        return texture;
    }

    // Division by the normalised shading, row by row.
    Image corrected = texture;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const std::size_t i = index_of(x, y, w);
            if (covered[i] == 0) {
                continue;
            }
            const double shade = std::min(
                5.0, std::max(0.2, std::max(dot_basis(sh_basis(normal_at(normals, i)), fit.coeff), 1.0) / fit.mean));
            for (int c = 0; c < color_channels; ++c) {
                corrected.at(x, y, c) = to_byte(static_cast<double>(texture.at(x, y, c)) / shade);
            }
        }
    }
    matte_shadows(corrected, normals, covered, color_channels, fit.level, options);

    if (options.strength < 1.0) {
        const double s = options.strength;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                for (int c = 0; c < color_channels; ++c) {
                    const double before = static_cast<double>(texture.at(x, y, c));
                    const double after = static_cast<double>(corrected.at(x, y, c));
                    corrected.at(x, y, c) = to_byte(before + s * (after - before));
                }
            }
        }
    }
    return corrected;
}

}  // namespace texturing

// -- RemoveLighting -----------------------------------------------------------

void RemoveLightingTask::declare_params(Params& params) const {
    params.declare({"strength", ParamType::Float, 0.5,
                    "How much of the correction to apply, 0 (texture unchanged) to 1 (fully "
                    "delighted)."});
    params.declare({"iterations", ParamType::Int, std::int64_t{30},
                    "Re-weighting rounds of the shading fit and Poisson sweeps of the shadow "
                    "matting (1 to 1000)."});
}

std::vector<Stage> RemoveLightingTask::stages() const {
    return {Stage{"delight", 0}};
}

void RemoveLightingTask::apply(Document& document, Params& params, const Progress& progress) {
    texturing::DelightOptions options;
    options.strength = params.get_float("strength");
    const std::int64_t iterations = params.get_int("iterations");
    if (!(options.strength >= 0.0 && options.strength <= 1.0)) {
        throw ValueError("RemoveLighting: strength must be between 0 and 1");
    }
    if (iterations < 1 || iterations > 1000) {
        throw ValueError("RemoveLighting: iterations must be within [1, 1000]");
    }
    options.iterations = static_cast<int>(iterations);

    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("RemoveLighting needs an active chunk");
    }
    const Chunk& view = *chunk;
    const Mesh& mesh = view.model();
    const std::vector<Image>& current = view.model_textures();
    if (mesh.empty() || mesh.uv_faces.size() != mesh.faces.size()) {
        throw ValueError("RemoveLighting: the model has no texture coordinates; run BuildUV first");
    }
    if (current.empty()) {
        throw ValueError("RemoveLighting: the model has no texture; run BuildTexture first");
    }
    if (static_cast<int>(current.size()) < texturing::mesh_page_count(mesh)) {
        throw ValueError("RemoveLighting: the texture has fewer pages than the UV layout; run "
                         "BuildTexture again");
    }
    progress.update("delight", 0.0);
    if (options.strength == 0.0) {
        progress.update("delight", 1.0);
        return;
    }

    std::vector<Image> result;
    result.reserve(current.size());
    for (std::size_t p = 0; p < current.size(); ++p) {
        const Image& page = current[p];
        if (page.empty()) {
            throw ValueError("RemoveLighting: page " + std::to_string(p) + " is empty");
        }
        if (page.width() > texturing::kSizeMax || page.height() > texturing::kSizeMax) {
            throw ValueError("RemoveLighting: page " + std::to_string(p) + " is too large");
        }
        std::vector<std::uint8_t> covered;
        const Image normals = texturing::bake_world_normal_page(
            mesh, static_cast<int>(p), page.width(), page.height(), 4, covered);
        result.push_back(texturing::remove_lighting_page(page, normals, covered, options));
        progress.update("delight", static_cast<double>(p + 1) / static_cast<double>(current.size()));
    }
    // Commit only after every page succeeded.
    chunk->model_textures() = std::move(result);
    progress.update("delight", 1.0);

    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "RemoveLighting: " << current.size() << " page(s), strength "
                            << options.strength;
    }
}

}  // namespace alphashape
