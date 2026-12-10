// Normal, occlusion and displacement maps. See texture_types.hpp.

#include "common/algorithm/texture/texture_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>

#include <Eigen/Geometry>

#include "base/utils/error.hpp"
#include "common/algorithm/texture/page_layout.hpp"

namespace alphashape::texturing {
namespace {

constexpr double kPi = 3.14159265358979323846;

/// One covered texel: where it is and which face (and barycentric weights)
/// supplies it.
struct Texel {
    int x = 0;
    int y = 0;
    std::int32_t face = 0;
    double w0 = 0.0;
    double w1 = 0.0;
    double w2 = 0.0;
};

bool on_page(const Mesh& mesh, std::size_t face, int page) {
    return mesh.uv_page.empty() ? page == 0 : mesh.uv_page[face] == page;
}

void check_inputs(const Mesh& mesh, int page, const MapOptions& options) {
    if (mesh.empty() || mesh.uv_faces.size() != mesh.faces.size()) {
        throw ValueError("texture maps: the mesh needs a UV layout");
    }
    if (options.size < 1 || options.size > 16384) {
        throw ValueError("texture maps: page size out of range");
    }
    if (page < 0 || page >= map_page_count(mesh)) {
        throw ValueError("texture maps: page index out of range");
    }
}

/// Texels covered by the faces of `page`, each assigned to the first face that
/// reaches its centre (texel (i, j) is centred at ((i + 0.5) / size, ...)).
std::vector<Texel> covered_texels(const Mesh& mesh, int page, int size) {
    std::vector<Texel> texels;
    std::vector<std::uint8_t> taken(static_cast<std::size_t>(size) * static_cast<std::size_t>(size),
                                    0);
    const double s = static_cast<double>(size);
    for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
        if (!on_page(mesh, f, page)) {
            continue;
        }
        const Eigen::Vector3i& uf = mesh.uv_faces[f];
        Eigen::Vector2d p[3];
        for (int k = 0; k < 3; ++k) {
            const Eigen::Vector2f& uv = mesh.uvs[static_cast<std::size_t>(uf[k])];
            p[k] = Eigen::Vector2d(static_cast<double>(uv.x()) * s, static_cast<double>(uv.y()) * s);
        }
        const double area = (p[1].x() - p[0].x()) * (p[2].y() - p[0].y()) -
                            (p[2].x() - p[0].x()) * (p[1].y() - p[0].y());
        if (std::abs(area) < 1e-12) {
            continue;
        }
        const int x0 = std::max(0, static_cast<int>(std::floor(std::min({p[0].x(), p[1].x(), p[2].x()}))));
        const int x1 = std::min(size - 1, static_cast<int>(std::ceil(std::max({p[0].x(), p[1].x(), p[2].x()}))));
        const int y0 = std::max(0, static_cast<int>(std::floor(std::min({p[0].y(), p[1].y(), p[2].y()}))));
        const int y1 = std::min(size - 1, static_cast<int>(std::ceil(std::max({p[0].y(), p[1].y(), p[2].y()}))));
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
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
                const std::size_t ti = static_cast<std::size_t>(y) * static_cast<std::size_t>(size) +
                                       static_cast<std::size_t>(x);
                if (taken[ti] != 0) {
                    continue;
                }
                taken[ti] = 1;
                Texel t;
                t.x = x;
                t.y = y;
                t.face = static_cast<std::int32_t>(f);
                t.w0 = w0;
                t.w1 = w1;
                t.w2 = w2;
                texels.push_back(t);
            }
        }
    }
    return texels;
}

/// Grow covered texels outward by `px` rings (4-neighbourhood), copying the
/// neighbour's channel values.
void dilate(Image& image, std::vector<std::uint8_t>& mask, int px) {
    const int w = image.width();
    const int h = image.height();
    const int channels = image.channels();
    for (int ring = 0; ring < px; ++ring) {
        const std::vector<std::uint8_t> before = mask;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
                                      static_cast<std::size_t>(x);
                if (before[i] != 0) {
                    continue;
                }
                const int nx[4] = {x - 1, x + 1, x, x};
                const int ny[4] = {y, y, y - 1, y + 1};
                for (int k = 0; k < 4; ++k) {
                    if (nx[k] < 0 || nx[k] >= w || ny[k] < 0 || ny[k] >= h) {
                        continue;
                    }
                    const std::size_t j = static_cast<std::size_t>(ny[k]) * static_cast<std::size_t>(w) +
                                          static_cast<std::size_t>(nx[k]);
                    if (before[j] == 0) {
                        continue;
                    }
                    for (int c = 0; c < channels; ++c) {
                        image.at(x, y, c) = image.at(nx[k], ny[k], c);
                    }
                    mask[i] = 1;
                    break;
                }
            }
        }
    }
}

std::vector<std::uint8_t> mask_of(const std::vector<Texel>& texels, int size) {
    std::vector<std::uint8_t> mask(static_cast<std::size_t>(size) * static_cast<std::size_t>(size), 0);
    for (const Texel& t : texels) {
        mask[static_cast<std::size_t>(t.y) * static_cast<std::size_t>(size) +
             static_cast<std::size_t>(t.x)] = 1;
    }
    return mask;
}

Eigen::Vector3d vertex_at(const Mesh& mesh, std::size_t face, int corner) {
    return mesh.vertices[static_cast<std::size_t>(mesh.faces[face][corner])];
}

/// Area-weighted vertex normals (unnormalised cross products summed).
std::vector<Eigen::Vector3d> smooth_normals(const Mesh& mesh) {
    std::vector<Eigen::Vector3d> normals(mesh.vertices.size(), Eigen::Vector3d::Zero());
    for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
        const Eigen::Vector3d n = (vertex_at(mesh, f, 1) - vertex_at(mesh, f, 0))
                                      .cross(vertex_at(mesh, f, 2) - vertex_at(mesh, f, 0));
        for (int k = 0; k < 3; ++k) {
            normals[static_cast<std::size_t>(mesh.faces[f][k])] += n;
        }
    }
    return normals;
}

Eigen::Vector2d uv_of(const Mesh& mesh, std::size_t face, int corner) {
    const Eigen::Vector2f& uv = mesh.uvs[static_cast<std::size_t>(mesh.uv_faces[face][corner])];
    return Eigen::Vector2d(static_cast<double>(uv.x()), static_cast<double>(uv.y()));
}

/// Orthonormal tangent frame of a face from its UVs. Returns false for a face
/// with no usable frame.
bool face_frame(const Mesh& mesh, std::size_t f, Eigen::Vector3d& T, Eigen::Vector3d& B,
                Eigen::Vector3d& N) {
    const Eigen::Vector3d e1 = vertex_at(mesh, f, 1) - vertex_at(mesh, f, 0);
    const Eigen::Vector3d e2 = vertex_at(mesh, f, 2) - vertex_at(mesh, f, 0);
    const Eigen::Vector3d cross = e1.cross(e2);
    if (cross.norm() < 1e-30) {
        return false;
    }
    N = cross.normalized();
    const Eigen::Vector2d d1 = uv_of(mesh, f, 1) - uv_of(mesh, f, 0);
    const Eigen::Vector2d d2 = uv_of(mesh, f, 2) - uv_of(mesh, f, 0);
    const double det = d1.x() * d2.y() - d2.x() * d1.y();
    if (std::abs(det) < 1e-20) {
        return false;
    }
    Eigen::Vector3d t = (e1 * d2.y() - e2 * d1.y()) / det;  // d position / d u
    t -= N * N.dot(t);
    if (t.norm() < 1e-30) {
        return false;
    }
    T = t.normalized();
    // Up in the image is decreasing v, so the second axis is -d position / d v;
    // its handedness (mirrored UVs) is taken from the uv winding.
    const Eigen::Vector3d dpdv = (e2 * d1.x() - e1 * d2.x()) / det;
    Eigen::Vector3d b = N.cross(T);
    if (b.dot(-dpdv) < 0.0) {
        b = -b;
    }
    B = b;
    return true;
}

}  // namespace

TextureType parse_texture_type(const std::string& text) {
    if (text == "diffuse") return TextureType::Diffuse;
    if (text == "normal") return TextureType::Normal;
    if (text == "occlusion") return TextureType::Occlusion;
    if (text == "displacement") return TextureType::Displacement;
    if (text == "multispectral") return TextureType::Multispectral;
    throw ValueError("texture_type must be \"diffuse\", \"normal\", \"occlusion\", "
                     "\"displacement\" or \"multispectral\", got \"" + text + "\"");
}

std::string to_string(TextureType type) {
    switch (type) {
        case TextureType::Diffuse: return "diffuse";
        case TextureType::Normal: return "normal";
        case TextureType::Occlusion: return "occlusion";
        case TextureType::Displacement: return "displacement";
        case TextureType::Multispectral: return "multispectral";
    }
    return "diffuse";
}

Eigen::Vector3d encode_normal(const Eigen::Vector3d& n) { return n * 0.5 + Eigen::Vector3d::Constant(0.5); }

Eigen::Vector3d decode_normal(const Eigen::Vector3d& colour) {
    const Eigen::Vector3d n = colour * 2.0 - Eigen::Vector3d::Constant(1.0);
    const double len = n.norm();
    return len > 0.0 ? Eigen::Vector3d(n / len) : Eigen::Vector3d(0.0, 0.0, 1.0);
}

std::array<std::uint8_t, 3> quantise_normal(const Eigen::Vector3d& n) {
    const Eigen::Vector3d e = encode_normal(n);
    std::array<std::uint8_t, 3> out{};
    for (std::size_t k = 0; k < 3; ++k) {
        const double v = std::clamp(e[static_cast<Eigen::Index>(k)], 0.0, 1.0) * 255.0;
        out[k] = static_cast<std::uint8_t>(std::lround(v));
    }
    return out;
}

Eigen::Vector3d dequantise_normal(const std::uint8_t* rgb) {
    return decode_normal(Eigen::Vector3d(static_cast<double>(rgb[0]) / 255.0,
                                         static_cast<double>(rgb[1]) / 255.0,
                                         static_cast<double>(rgb[2]) / 255.0));
}

int map_page_count(const Mesh& mesh) { return mesh_page_count(mesh); }

double default_occlusion_radius(const Mesh& mesh) {
    if (mesh.vertices.empty()) {
        return 0.0;
    }
    Eigen::Vector3d lo = mesh.vertices.front();
    Eigen::Vector3d hi = lo;
    for (const Eigen::Vector3d& v : mesh.vertices) {
        lo = lo.cwiseMin(v);
        hi = hi.cwiseMax(v);
    }
    return 0.05 * (hi - lo).norm();
}

Image bake_normal_page(const Mesh& mesh, int page, const MapOptions& options) {
    check_inputs(mesh, page, options);
    const int size = options.size;
    Image image(size, size, 3);
    const std::array<std::uint8_t, 3> flat = quantise_normal(Eigen::Vector3d(0.0, 0.0, 1.0));
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            for (int c = 0; c < 3; ++c) {
                image.at(x, y, c) = flat[static_cast<std::size_t>(c)];
            }
        }
    }
    const std::vector<Eigen::Vector3d> vertex_normals = smooth_normals(mesh);
    const std::vector<Texel> texels = covered_texels(mesh, page, size);
    std::vector<std::uint8_t> mask = mask_of(texels, size);
    for (const Texel& t : texels) {
        const std::size_t f = static_cast<std::size_t>(t.face);
        Eigen::Vector3d T = Eigen::Vector3d::Zero();
        Eigen::Vector3d B = Eigen::Vector3d::Zero();
        Eigen::Vector3d N = Eigen::Vector3d::Zero();
        if (!face_frame(mesh, f, T, B, N)) {
            continue;
        }
        Eigen::Vector3d ns = vertex_normals[static_cast<std::size_t>(mesh.faces[f][0])] * t.w0 +
                             vertex_normals[static_cast<std::size_t>(mesh.faces[f][1])] * t.w1 +
                             vertex_normals[static_cast<std::size_t>(mesh.faces[f][2])] * t.w2;
        if (ns.norm() < 1e-30) {
            ns = N;
        }
        ns.normalize();
        Eigen::Vector3d local(ns.dot(T), ns.dot(B), ns.dot(N));
        if (local.norm() < 1e-30) {
            local = Eigen::Vector3d(0.0, 0.0, 1.0);
        }
        local.normalize();
        const std::array<std::uint8_t, 3> rgb = quantise_normal(local);
        for (int c = 0; c < 3; ++c) {
            image.at(t.x, t.y, c) = rgb[static_cast<std::size_t>(c)];
        }
    }
    dilate(image, mask, options.dilation_px);
    return image;
}

Image bake_occlusion_page(const Mesh& mesh, const TriangleBvh& bvh, int page,
                          const MapOptions& options) {
    check_inputs(mesh, page, options);
    if (options.occlusion_rays < 1 || options.occlusion_rays > 4096) {
        throw ValueError("texture maps: occlusion_rays must be between 1 and 4096");
    }
    const int size = options.size;
    const int rays = options.occlusion_rays;
    const double radius = options.occlusion_radius > 0.0 ? options.occlusion_radius
                                                         : default_occlusion_radius(mesh);
    const double offset = std::max(radius * 1e-3, 1e-9);

    Image image(size, size, 1);
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            image.at(x, y, 0) = 255;
        }
    }
    const std::vector<Texel> texels = covered_texels(mesh, page, size);
    std::vector<std::uint8_t> mask = mask_of(texels, size);
    std::vector<std::uint8_t> value(texels.size(), 255);

    // Cosine-weighted hemisphere directions from a Hammersley set; each texel
    // spins the set about the normal by a hash of its position, so neighbouring
    // texels do not share a sampling pattern.
    std::vector<std::array<double, 3>> local(static_cast<std::size_t>(rays));
    std::vector<double> phi0(static_cast<std::size_t>(rays));
    for (int k = 0; k < rays; ++k) {
        std::uint32_t bits = static_cast<std::uint32_t>(k);
        bits = (bits << 16U) | (bits >> 16U);
        bits = ((bits & 0x55555555U) << 1U) | ((bits & 0xAAAAAAAAU) >> 1U);
        bits = ((bits & 0x33333333U) << 2U) | ((bits & 0xCCCCCCCCU) >> 2U);
        bits = ((bits & 0x0F0F0F0FU) << 4U) | ((bits & 0xF0F0F0F0U) >> 4U);
        bits = ((bits & 0x00FF00FFU) << 8U) | ((bits & 0xFF00FF00U) >> 8U);
        const double u1 = (static_cast<double>(k) + 0.5) / static_cast<double>(rays);
        const double u2 = static_cast<double>(bits) / 4294967296.0;
        const double r = std::sqrt(u1);
        phi0[static_cast<std::size_t>(k)] = 2.0 * kPi * u2;
        local[static_cast<std::size_t>(k)] = {r, 0.0, std::sqrt(1.0 - u1)};
    }

    const std::int64_t count = static_cast<std::int64_t>(texels.size());
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(dynamic, 256)
#endif
    for (std::int64_t i = 0; i < count; ++i) {
        const Texel& t = texels[static_cast<std::size_t>(i)];
        const std::size_t f = static_cast<std::size_t>(t.face);
        const Eigen::Vector3d cross = (vertex_at(mesh, f, 1) - vertex_at(mesh, f, 0))
                                          .cross(vertex_at(mesh, f, 2) - vertex_at(mesh, f, 0));
        if (cross.norm() < 1e-30) {
            continue;
        }
        const Eigen::Vector3d N = cross.normalized();
        const Eigen::Vector3d P = vertex_at(mesh, f, 0) * t.w0 + vertex_at(mesh, f, 1) * t.w1 +
                                  vertex_at(mesh, f, 2) * t.w2;
        const Eigen::Vector3d helper = std::abs(N.x()) < 0.9 ? Eigen::Vector3d::UnitX()
                                                              : Eigen::Vector3d::UnitY();
        const Eigen::Vector3d U = N.cross(helper).normalized();
        const Eigen::Vector3d V = N.cross(U);
        std::uint32_t h = static_cast<std::uint32_t>(t.x) * 73856093U ^
                          static_cast<std::uint32_t>(t.y) * 19349663U;
        h ^= h >> 13U;
        h *= 0x5BD1E995U;
        h ^= h >> 15U;
        const double spin = 2.0 * kPi * static_cast<double>(h & 0xFFFFU) / 65536.0;
        const Eigen::Vector3d origin = P + N * offset;
        int hits = 0;
        for (int k = 0; k < rays; ++k) {
            const std::array<double, 3>& l = local[static_cast<std::size_t>(k)];
            const double phi = phi0[static_cast<std::size_t>(k)] + spin;
            const Eigen::Vector3d dir =
                U * (l[0] * std::cos(phi)) + V * (l[0] * std::sin(phi)) + N * l[2];
            if (bvh.any_hit(origin, dir, radius)) {
                ++hits;
            }
        }
        const double open = 1.0 - static_cast<double>(hits) / static_cast<double>(rays);
        value[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(std::lround(open * 255.0));
    }
    for (std::size_t i = 0; i < texels.size(); ++i) {
        image.at(texels[i].x, texels[i].y, 0) = value[i];
    }
    dilate(image, mask, options.dilation_px);
    return image;
}

DisplacementField displacement_field(const Mesh& mesh) {
    DisplacementField field;
    const std::size_t nf = mesh.faces.size();
    field.corner_height.assign(nf, {0.0, 0.0, 0.0});
    if (mesh.empty() || mesh.uv_faces.size() != nf) {
        throw ValueError("texture maps: the mesh needs a UV layout");
    }
    // Charts: faces joined across an edge whose two UV indices match.
    std::vector<std::size_t> parent(nf);
    for (std::size_t i = 0; i < nf; ++i) {
        parent[i] = i;
    }
    auto find = [&](std::size_t a) {
        while (parent[a] != a) {
            parent[a] = parent[parent[a]];
            a = parent[a];
        }
        return a;
    };
    std::unordered_map<std::uint64_t, std::size_t> edge_owner;
    for (std::size_t f = 0; f < nf; ++f) {
        for (int k = 0; k < 3; ++k) {
            const std::uint64_t a = static_cast<std::uint64_t>(mesh.uv_faces[f][k]);
            const std::uint64_t b = static_cast<std::uint64_t>(mesh.uv_faces[f][(k + 1) % 3]);
            const std::uint64_t key = (std::min(a, b) << 32U) | std::max(a, b);
            const auto it = edge_owner.find(key);
            if (it == edge_owner.end()) {
                edge_owner.emplace(key, f);
            } else {
                parent[find(f)] = find(it->second);
            }
        }
    }
    struct Plane {
        Eigen::Vector3d normal = Eigen::Vector3d::Zero();
        Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
        double area = 0.0;
    };
    std::unordered_map<std::size_t, Plane> planes;
    for (std::size_t f = 0; f < nf; ++f) {
        const Eigen::Vector3d cross = (vertex_at(mesh, f, 1) - vertex_at(mesh, f, 0))
                                          .cross(vertex_at(mesh, f, 2) - vertex_at(mesh, f, 0));
        const double area = 0.5 * cross.norm();
        Plane& p = planes[find(f)];
        p.normal += cross;
        p.centroid += area * (vertex_at(mesh, f, 0) + vertex_at(mesh, f, 1) + vertex_at(mesh, f, 2)) / 3.0;
        p.area += area;
    }
    bool any = false;
    double lo = 0.0;
    double hi = 0.0;
    for (std::size_t f = 0; f < nf; ++f) {
        const Plane& p = planes[find(f)];
        if (p.area <= 0.0 || p.normal.norm() < 1e-30) {
            continue;
        }
        const Eigen::Vector3d n = p.normal.normalized();
        const Eigen::Vector3d c = p.centroid / p.area;
        for (int k = 0; k < 3; ++k) {
            const double h = (vertex_at(mesh, f, k) - c).dot(n);
            field.corner_height[f][static_cast<std::size_t>(k)] = h;
            lo = any ? std::min(lo, h) : h;
            hi = any ? std::max(hi, h) : h;
            any = true;
        }
    }
    field.lo = lo;
    field.hi = hi;
    return field;
}

Image bake_displacement_page(const Mesh& mesh, const DisplacementField& field, int page,
                             const MapOptions& options) {
    check_inputs(mesh, page, options);
    if (field.corner_height.size() != mesh.faces.size()) {
        throw ValueError("texture maps: the displacement field does not match the mesh");
    }
    const int size = options.size;
    Image image(size, size, 1);
    const double span = field.hi - field.lo;
    // Texels outside every chart read as height 0 (clamped into the range).
    const std::uint8_t base = static_cast<std::uint8_t>(
        span > 0.0 ? std::lround(std::clamp(-field.lo / span, 0.0, 1.0) * 255.0) : 0);
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            image.at(x, y, 0) = base;
        }
    }
    const std::vector<Texel> texels = covered_texels(mesh, page, size);
    std::vector<std::uint8_t> mask = mask_of(texels, size);
    for (const Texel& t : texels) {
        const std::array<double, 3>& h = field.corner_height[static_cast<std::size_t>(t.face)];
        const double height = h[0] * t.w0 + h[1] * t.w1 + h[2] * t.w2;
        double v = span > 0.0 ? (height - field.lo) / span : 0.0;
        v = std::clamp(v, 0.0, 1.0);
        image.at(t.x, t.y, 0) = static_cast<std::uint8_t>(std::lround(v * 255.0));
    }
    dilate(image, mask, options.dilation_px);
    return image;
}

double decode_displacement(std::uint8_t value, double lo, double hi) {
    return lo + static_cast<double>(value) / 255.0 * (hi - lo);
}

}  // namespace alphashape::texturing
