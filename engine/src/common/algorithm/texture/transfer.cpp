// Texture transfer and assigned images; see transfer.hpp.

#include "common/algorithm/texture/transfer.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <system_error>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "base/utils/error.hpp"
#include "common/algorithm/mesh/transfer.hpp"
#include "common/algorithm/texture/page_layout.hpp"

namespace alphashape::texturing {
namespace {

using Vec3 = Eigen::Vector3d;

/// Closest point of triangle (a, b, c) to p; `bary` receives its barycentrics.
Vec3 closest_on_triangle(const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c,
                         Vec3& bary) {
    const Vec3 ab = b - a;
    const Vec3 ac = c - a;
    const Vec3 ap = p - a;
    const double d1 = ab.dot(ap);
    const double d2 = ac.dot(ap);
    if (d1 <= 0.0 && d2 <= 0.0) {
        bary = Vec3(1.0, 0.0, 0.0);
        return a;
    }
    const Vec3 bp = p - b;
    const double d3 = ab.dot(bp);
    const double d4 = ac.dot(bp);
    if (d3 >= 0.0 && d4 <= d3) {
        bary = Vec3(0.0, 1.0, 0.0);
        return b;
    }
    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        const double v = d1 / (d1 - d3);
        bary = Vec3(1.0 - v, v, 0.0);
        return a + ab * v;
    }
    const Vec3 cp = p - c;
    const double d5 = ab.dot(cp);
    const double d6 = ac.dot(cp);
    if (d6 >= 0.0 && d5 <= d6) {
        bary = Vec3(0.0, 0.0, 1.0);
        return c;
    }
    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        const double w = d2 / (d2 - d6);
        bary = Vec3(1.0 - w, 0.0, w);
        return a + ac * w;
    }
    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        const double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        bary = Vec3(0.0, 1.0 - w, w);
        return b + (c - b) * w;
    }
    const double denom = 1.0 / (va + vb + vc);
    const double v = vb * denom;
    const double w = vc * denom;
    bary = Vec3(1.0 - v - w, v, w);
    return a + ab * v + ac * w;
}

/// Uniform grid over the triangles of one mesh for closest-point queries.
class SurfaceIndex {
public:
    explicit SurfaceIndex(const Mesh& mesh) : mesh_(mesh) {
        Vec3 lo = Vec3::Constant(std::numeric_limits<double>::max());
        Vec3 hi = Vec3::Constant(std::numeric_limits<double>::lowest());
        for (const Vec3& v : mesh.vertices) {
            lo = lo.cwiseMin(v);
            hi = hi.cwiseMax(v);
        }
        double edge_sum = 0.0;
        for (const Eigen::Vector3i& f : mesh.faces) {
            const Vec3& a = vertex(f[0]);
            const Vec3& b = vertex(f[1]);
            const Vec3& c = vertex(f[2]);
            edge_sum += std::max({(b - a).norm(), (c - b).norm(), (a - c).norm()});
        }
        const double mean_edge = edge_sum / static_cast<double>(mesh.faces.size());
        const Vec3 extent = hi - lo;
        double cell = std::max(2.0 * mean_edge, extent.maxCoeff() / 256.0);
        if (!(cell > 0.0)) {
            cell = 1.0;
        }
        origin_ = lo;
        cell_ = cell;
        // Cap the cell count so a sliver mesh cannot ask for a huge grid.
        for (;;) {
            for (int k = 0; k < 3; ++k) {
                dims_[k] = static_cast<int>(std::floor(extent[k] / cell_)) + 1;
            }
            const double total = static_cast<double>(dims_[0]) * static_cast<double>(dims_[1]) *
                                 static_cast<double>(dims_[2]);
            if (total <= 4.0e6) {
                break;
            }
            cell_ *= 1.5;
        }
        const std::size_t cells = static_cast<std::size_t>(dims_[0]) *
                                  static_cast<std::size_t>(dims_[1]) *
                                  static_cast<std::size_t>(dims_[2]);
        start_.assign(cells + 1, 0);
        for (int pass = 0; pass < 2; ++pass) {
            std::vector<std::int32_t> cursor;
            if (pass == 1) {
                for (std::size_t i = 0; i < cells; ++i) {
                    start_[i + 1] += start_[i];
                }
                items_.resize(static_cast<std::size_t>(start_[cells]));
                cursor.assign(start_.begin(), start_.end() - 1);
            }
            for (std::size_t fi = 0; fi < mesh.faces.size(); ++fi) {
                const Eigen::Vector3i& f = mesh.faces[fi];
                const Vec3 tlo = vertex(f[0]).cwiseMin(vertex(f[1])).cwiseMin(vertex(f[2]));
                const Vec3 thi = vertex(f[0]).cwiseMax(vertex(f[1])).cwiseMax(vertex(f[2]));
                int c0[3];
                int c1[3];
                for (int k = 0; k < 3; ++k) {
                    c0[k] = clamp_cell(tlo[k], k);
                    c1[k] = clamp_cell(thi[k], k);
                }
                for (int z = c0[2]; z <= c1[2]; ++z) {
                    for (int y = c0[1]; y <= c1[1]; ++y) {
                        for (int x = c0[0]; x <= c1[0]; ++x) {
                            const std::size_t ci = cell_index(x, y, z);
                            if (pass == 0) {
                                ++start_[ci + 1];
                            } else {
                                items_[static_cast<std::size_t>(cursor[ci]++)] =
                                    static_cast<std::int32_t>(fi);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Closest face to `p`. `hint` (or -1) is a face likely to be near; it only
    /// tightens the search bound, never changes the answer. Returns the face and
    /// writes its barycentrics for the closest point.
    int closest(const Vec3& p, int hint, Vec3& bary_out) const {
        double best = std::numeric_limits<double>::max();
        int best_face = -1;
        Vec3 tmp = Vec3::Zero();
        const auto consider = [&](int face) {
            const Eigen::Vector3i& f = mesh_.faces[static_cast<std::size_t>(face)];
            const Vec3 q = closest_on_triangle(p, vertex(f[0]), vertex(f[1]), vertex(f[2]), tmp);
            const double d = (q - p).squaredNorm();
            if (d < best) {
                best = d;
                best_face = face;
                bary_out = tmp;
            }
        };
        if (hint >= 0) {
            consider(hint);
        }
        int c[3];
        for (int k = 0; k < 3; ++k) {
            c[k] = clamp_cell(p[k], k);
        }
        const int max_ring = std::max({dims_[0], dims_[1], dims_[2]});
        for (int r = 0; r <= max_ring; ++r) {
            for (int z = std::max(0, c[2] - r); z <= std::min(dims_[2] - 1, c[2] + r); ++z) {
                for (int y = std::max(0, c[1] - r); y <= std::min(dims_[1] - 1, c[1] + r); ++y) {
                    for (int x = std::max(0, c[0] - r); x <= std::min(dims_[0] - 1, c[0] + r);
                         ++x) {
                        const int ring = std::max({std::abs(x - c[0]), std::abs(y - c[1]),
                                                   std::abs(z - c[2])});
                        if (ring != r) {
                            continue;
                        }
                        const std::size_t ci = cell_index(x, y, z);
                        for (std::int32_t i = start_[ci]; i < start_[ci + 1]; ++i) {
                            consider(items_[static_cast<std::size_t>(i)]);
                        }
                    }
                }
            }
            if (best_face >= 0) {
                const double reach = static_cast<double>(r) * cell_;
                if (best <= reach * reach) {
                    break;
                }
            }
        }
        return best_face;
    }

private:
    const Vec3& vertex(int i) const { return mesh_.vertices[static_cast<std::size_t>(i)]; }
    int clamp_cell(double v, int axis) const {
        const int i = static_cast<int>(std::floor((v - origin_[axis]) / cell_));
        return std::clamp(i, 0, dims_[axis] - 1);
    }
    std::size_t cell_index(int x, int y, int z) const {
        return (static_cast<std::size_t>(z) * static_cast<std::size_t>(dims_[1]) +
                static_cast<std::size_t>(y)) *
                   static_cast<std::size_t>(dims_[0]) +
               static_cast<std::size_t>(x);
    }

    const Mesh& mesh_;
    Vec3 origin_ = Vec3::Zero();
    double cell_ = 1.0;
    int dims_[3] = {1, 1, 1};
    std::vector<std::int32_t> start_;
    std::vector<std::int32_t> items_;
};

/// Bilinear read, (0,0) the centre of the top-left pixel, edges clamp.
void sample_bilinear(const Image& image, double x, double y, double* out) {
    const int w = image.width();
    const int h = image.height();
    const double fx = std::floor(x);
    const double fy = std::floor(y);
    const double tx = x - fx;
    const double ty = y - fy;
    const int x0 = std::clamp(static_cast<int>(fx), 0, w - 1);
    const int y0 = std::clamp(static_cast<int>(fy), 0, h - 1);
    const int x1 = std::clamp(static_cast<int>(fx) + 1, 0, w - 1);
    const int y1 = std::clamp(static_cast<int>(fy) + 1, 0, h - 1);
    for (int c = 0; c < image.channels(); ++c) {
        const double a = static_cast<double>(image.at(x0, y0, c));
        const double b = static_cast<double>(image.at(x1, y0, c));
        const double d = static_cast<double>(image.at(x0, y1, c));
        const double e = static_cast<double>(image.at(x1, y1, c));
        out[c] = (a * (1.0 - tx) + b * tx) * (1.0 - ty) + (d * (1.0 - tx) + e * tx) * ty;
    }
}

Eigen::Vector3d barycentric2(const Eigen::Vector2d* d, double det, double px, double py) {
    const double b1 =
        ((px - d[0].x()) * (d[2].y() - d[0].y()) - (d[2].x() - d[0].x()) * (py - d[0].y())) / det;
    const double b2 =
        ((d[1].x() - d[0].x()) * (py - d[0].y()) - (px - d[0].x()) * (d[1].y() - d[0].y())) / det;
    return Eigen::Vector3d(1.0 - b1 - b2, b1, b2);
}

void check_layout(const Mesh& mesh, const char* what) {
    if (mesh.uv_faces.empty() || mesh.uv_faces.size() != mesh.faces.size()) {
        throw ValueError(std::string("transfer: the ") + what +
                         " model has no texture coordinates for every face");
    }
    for (const Eigen::Vector3i& uv : mesh.uv_faces) {
        for (int k = 0; k < 3; ++k) {
            if (uv[k] < 0 || static_cast<std::size_t>(uv[k]) >= mesh.uvs.size()) {
                throw ValueError(std::string("transfer: the ") + what +
                                 " model has a uv index outside its uv pool");
            }
        }
    }
    for (const Eigen::Vector3i& f : mesh.faces) {
        for (int k = 0; k < 3; ++k) {
            if (f[k] < 0 || static_cast<std::size_t>(f[k]) >= mesh.vertices.size()) {
                throw ValueError(std::string("transfer: the ") + what +
                                 " model has a face index outside its vertices");
            }
        }
    }
}

int face_page(const Mesh& mesh, std::size_t face) {
    return mesh.uv_page.size() == mesh.faces.size() ? mesh.uv_page[face] : 0;
}

}  // namespace

bool has_same_topology(const Mesh& a, const Mesh& b) {
    return a.faces == b.faces && a.vertices == b.vertices;
}

void transfer_uv(Mesh& destination, const Mesh& source) {
    if (destination.faces.size() != source.faces.size()) {
        throw ValueError("transfer_uv: the models have different face counts (destination " +
                         std::to_string(destination.faces.size()) + ", source " +
                         std::to_string(source.faces.size()) + ")");
    }
    if (destination.faces != source.faces) {
        throw ValueError("transfer_uv: the models have the same face count (" +
                         std::to_string(source.faces.size()) +
                         ") but different connectivity, so the layout cannot be copied");
    }
    if (source.uv_faces.size() != source.faces.size() || source.uv_faces.empty()) {
        throw ValueError("transfer_uv: the source model has no texture coordinates");
    }
    destination.uvs = source.uvs;
    destination.uv_faces = source.uv_faces;
    destination.uv_page = source.uv_page;
}

Image transfer_texture_surface(const Mesh& destination, int destination_page, const Mesh& source,
                               const std::vector<Image>& source_pages, int width, int height,
                               int gutter_px) {
    if (width <= 0 || height <= 0) {
        throw ValueError("transfer: the output size must be positive");
    }
    if (source_pages.empty()) {
        throw ValueError("transfer: the source model has no texture");
    }
    const int channels = source_pages.front().channels();
    for (const Image& page : source_pages) {
        if (page.empty()) {
            throw ValueError("transfer: a source texture page is empty");
        }
        if (page.channels() != channels) {
            throw ValueError("transfer: the source pages have differing channel counts");
        }
    }
    if (source.faces.empty() || destination.faces.empty()) {
        throw ValueError("transfer: both models need faces");
    }
    check_layout(destination, "destination");
    check_layout(source, "source");
    for (std::size_t f = 0; f < source.faces.size(); ++f) {
        const int page = face_page(source, f);
        if (page < 0 || static_cast<std::size_t>(page) >= source_pages.size()) {
            throw ValueError("transfer: source face " + std::to_string(f) + " addresses page " +
                             std::to_string(page) + " but the source has " +
                             std::to_string(source_pages.size()) + " page(s)");
        }
    }

    const SurfaceIndex index(source);
    Image out(width, height, channels);
    std::vector<std::uint8_t> covered(
        static_cast<std::size_t>(width) * static_cast<std::size_t>(height), 0);
    const double offsets[2] = {-0.25, 0.25};
    constexpr double kEps = 1e-9;
    int hint = -1;

    for (std::size_t f = 0; f < destination.faces.size(); ++f) {
        if (face_page(destination, f) != destination_page) {
            continue;
        }
        Eigen::Vector2d d[3];
        Vec3 pos[3];
        for (int k = 0; k < 3; ++k) {
            const Eigen::Vector2f du =
                destination.uvs[static_cast<std::size_t>(destination.uv_faces[f][k])];
            d[k] = Eigen::Vector2d(static_cast<double>(du.x()) * width,
                                   static_cast<double>(du.y()) * height);
            pos[k] = destination.vertices[static_cast<std::size_t>(destination.faces[f][k])];
        }
        const double det = (d[1].x() - d[0].x()) * (d[2].y() - d[0].y()) -
                           (d[2].x() - d[0].x()) * (d[1].y() - d[0].y());
        if (std::abs(det) < 1e-12) {
            continue;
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
                if (barycentric2(d, det, px, py).minCoeff() < -kEps) {
                    continue;
                }
                double acc[3] = {0.0, 0.0, 0.0};
                for (const double oy : offsets) {
                    for (const double ox : offsets) {
                        const Vec3 c = barycentric2(d, det, px + ox, py + oy);
                        const Vec3 p = c.x() * pos[0] + c.y() * pos[1] + c.z() * pos[2];
                        Vec3 bary = Vec3::Zero();
                        const int sf = index.closest(p, hint, bary);
                        hint = sf;
                        const std::size_t s = static_cast<std::size_t>(sf);
                        Eigen::Vector2d su = Eigen::Vector2d::Zero();
                        for (int k = 0; k < 3; ++k) {
                            const Eigen::Vector2f u =
                                source.uvs[static_cast<std::size_t>(source.uv_faces[s][k])];
                            su += bary[k] * Eigen::Vector2d(static_cast<double>(u.x()),
                                                            static_cast<double>(u.y()));
                        }
                        const Image& page =
                            source_pages[static_cast<std::size_t>(face_page(source, s))];
                        double rgb[3] = {0.0, 0.0, 0.0};
                        sample_bilinear(page, su.x() * page.width() - 0.5,
                                        su.y() * page.height() - 0.5, rgb);
                        for (int ch = 0; ch < channels; ++ch) {
                            acc[ch] += rgb[ch];
                        }
                    }
                }
                for (int ch = 0; ch < channels; ++ch) {
                    const double value = std::clamp(acc[ch] * 0.25, 0.0, 255.0);
                    out.at(tx, ty, ch) = static_cast<std::uint8_t>(std::lround(value));
                }
                covered[static_cast<std::size_t>(ty) * static_cast<std::size_t>(width) +
                        static_cast<std::size_t>(tx)] = 1;
            }
        }
    }

    // Gutter: grow the covered texels outward, one ring per pass.
    for (int pass = 0; pass < gutter_px; ++pass) {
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

std::vector<Image> transfer_texture_pages(const Mesh& destination, const Mesh& source,
                                          const std::vector<Image>& source_pages, int size,
                                          int gutter_px) {
    if (source_pages.empty()) {
        throw ValueError("transfer: the source model has no texture");
    }
    check_layout(destination, "destination");
    std::vector<Image> pages;
    const bool single = source_pages.size() == 1 && destination.uv_page.empty() &&
                        source.uv_page.empty();
    if (single && has_same_topology(destination, source)) {
        // Same triangles, one page: the exact barycentric re-bake.
        pages.push_back(::alphashape::transfer_texture(destination, source, source_pages[0],
                                                       size, size));
        return pages;
    }
    const int count = mesh_page_count(destination);
    for (int page = 0; page < count; ++page) {
        pages.push_back(
            transfer_texture_surface(destination, page, source, source_pages, size, size,
                                     gutter_px));
    }
    return pages;
}

std::vector<FaceAssignment> parse_assigned_images(
    const Meta& meta, std::size_t face_count,
    const std::vector<std::pair<std::int32_t, std::string>>& cameras) {
    std::vector<FaceAssignment> out;
    const std::string prefix = kAssignImagePrefix;
    const auto parse_index = [](const std::string& text, std::int64_t& value) {
        if (text.empty()) {
            return false;
        }
        const char* begin = text.data();
        const char* end = begin + text.size();
        const auto result = std::from_chars(begin, end, value);
        return result.ec == std::errc() && result.ptr == end;
    };
    for (const auto& item : meta.items) {
        if (item.first.compare(0, prefix.size(), prefix) != 0) {
            continue;
        }
        const std::string range = item.first.substr(prefix.size());
        FaceAssignment a;
        const std::size_t dash = range.find('-');
        bool ok = false;
        if (dash == std::string::npos) {
            ok = parse_index(range, a.first);
            a.last = a.first;
        } else {
            ok = parse_index(range.substr(0, dash), a.first) &&
                 parse_index(range.substr(dash + 1), a.last);
        }
        if (!ok) {
            throw ValueError("AssignImage: '" + range + "' is not a face index or a first-last range");
        }
        if (a.first > a.last) {
            throw ValueError("AssignImage: the face range '" + range + "' is inverted");
        }
        if (a.first < 0 || static_cast<std::uint64_t>(a.last) >= face_count) {
            throw ValueError("AssignImage: the face range '" + range + "' is outside the model's " +
                             std::to_string(face_count) + " faces");
        }
        bool found = false;
        std::int64_t id = 0;
        if (parse_index(item.second, id)) {
            for (const auto& camera : cameras) {
                if (camera.first == id) {
                    a.camera_id = camera.first;
                    found = true;
                    break;
                }
            }
        }
        if (!found) {
            for (const auto& camera : cameras) {
                if (camera.second == item.second) {
                    a.camera_id = camera.first;
                    found = true;
                    break;
                }
            }
        }
        if (!found) {
            throw ValueError("AssignImage: '" + item.second + "' (faces " + range +
                             ") is not a camera id or label of this chunk");
        }
        out.push_back(a);
    }
    return out;
}

void apply_assigned_images(FaceViews& face_views, const std::vector<FaceAssignment>& assignments,
                           const std::vector<TexView>& views) {
    for (const FaceAssignment& a : assignments) {
        int view_index = -1;
        for (std::size_t v = 0; v < views.size(); ++v) {
            if (views[v].camera_id == a.camera_id) {
                view_index = static_cast<int>(v);
                break;
            }
        }
        if (view_index < 0) {
            throw ValueError("AssignImage: camera " + std::to_string(a.camera_id) +
                             " is disabled or not aligned, so it cannot texture faces " +
                             std::to_string(a.first) + "-" + std::to_string(a.last));
        }
        if (face_views.best.size() != face_views.visible.size() ||
            static_cast<std::uint64_t>(a.last) >= face_views.best.size()) {
            throw ValueError("AssignImage: the face views do not cover face " +
                             std::to_string(a.last));
        }
        for (std::int64_t f = a.first; f <= a.last; ++f) {
            const std::size_t i = static_cast<std::size_t>(f);
            face_views.best[i] = view_index;
            face_views.visible[i] = {view_index};
        }
    }
}

}  // namespace alphashape::texturing
