// Photoconsistency scoring for face-to-view selection; see zncc_views.hpp.

#include "common/algorithm/texture/zncc_views.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <vector>

#include <Eigen/Geometry>

#include "base/utils/error.hpp"
#include "model/mesh/rasterize.hpp"

namespace alphashape::texturing {
namespace {

using PackedParams = std::array<double, kCalibrationParamCount>;

PackedParams pack_calibration(const Calibration& c) {
    return PackedParams{c.f, c.cx, c.cy,  c.b1, c.b2, c.k1, c.k2,
                        c.k3, c.k4, c.p1, c.p2, c.p3, c.p4};
}

/// Grey level at continuous pixel position (x, y) (pixel centres at +0.5),
/// bilinear. False when the 2x2 footprint leaves the image.
bool sample_grey(const Image& img, double x, double y, double* out) {
    const double fx = x - 0.5;
    const double fy = y - 0.5;
    const double x0d = std::floor(fx);
    const double y0d = std::floor(fy);
    if (!(x0d >= 0.0 && y0d >= 0.0 && x0d + 1.0 < static_cast<double>(img.width()) &&
          y0d + 1.0 < static_cast<double>(img.height()))) {
        return false;
    }
    const int x0 = static_cast<int>(x0d);
    const int y0 = static_cast<int>(y0d);
    const double ax = fx - x0d;
    const double ay = fy - y0d;
    const auto grey = [&img](int px, int py) {
        if (img.channels() == 1) {
            return static_cast<double>(img.at(px, py, 0));
        }
        return 0.299 * static_cast<double>(img.at(px, py, 0)) +
               0.587 * static_cast<double>(img.at(px, py, 1)) +
               0.114 * static_cast<double>(img.at(px, py, 2));
    };
    const double top = (1.0 - ax) * grey(x0, y0) + ax * grey(x0 + 1, y0);
    const double bot = (1.0 - ax) * grey(x0, y0 + 1) + ax * grey(x0 + 1, y0 + 1);
    *out = (1.0 - ay) * top + ay * bot;
    return true;
}

/// Barycentric sample positions (u, v): a grid x grid lattice over the unit
/// square, with points past the diagonal folded back into the triangle.
std::vector<std::array<double, 2>> make_lattice(int grid) {
    std::vector<std::array<double, 2>> pts;
    pts.reserve(static_cast<std::size_t>(grid) * static_cast<std::size_t>(grid));
    for (int j = 0; j < grid; ++j) {
        for (int i = 0; i < grid; ++i) {
            double u = (static_cast<double>(i) + 0.5) / static_cast<double>(grid);
            double v = (static_cast<double>(j) + 0.5) / static_cast<double>(grid);
            if (u + v > 1.0) {
                u = 1.0 - u;
                v = 1.0 - v;
            }
            pts.push_back({u, v});
        }
    }
    return pts;
}

/// Shared immutable state of the refiner.
struct ZnccState {
    const Mesh* mesh = nullptr;
    const std::vector<TexView>* views = nullptr;
    ZnccOptions options;
    std::vector<PackedParams> params;
    std::vector<std::array<double, 2>> lattice;
};

/// Grey samples of one face in one view; `ok[i]` marks a valid sample.
struct FaceSamples {
    std::vector<double> value;
    std::vector<char> ok;
};

FaceSamples sample_face(const ZnccState& st, std::size_t face, std::size_t vi) {
    const TexView& view = (*st.views)[vi];
    const Eigen::Vector3i& idx = st.mesh->faces[face];
    const Eigen::Vector3d& a = st.mesh->vertices[static_cast<std::size_t>(idx[0])];
    const Eigen::Vector3d ab = st.mesh->vertices[static_cast<std::size_t>(idx[1])] - a;
    const Eigen::Vector3d ac = st.mesh->vertices[static_cast<std::size_t>(idx[2])] - a;
    FaceSamples s;
    s.value.assign(st.lattice.size(), 0.0);
    s.ok.assign(st.lattice.size(), 0);
    for (std::size_t i = 0; i < st.lattice.size(); ++i) {
        const Eigen::Vector3d p = a + st.lattice[i][0] * ab + st.lattice[i][1] * ac;
        const Eigen::Vector3d xc = view.R * p + view.t;
        double px[2];
        if (!try_project_point<double>(view.calibration.type, view.calibration.width,
                                       view.calibration.height, st.params[vi].data(),
                                       xc.data(), px)) {
            continue;
        }
        double g = 0.0;
        if (sample_grey(*view.image, px[0], px[1], &g)) {
            s.value[i] = g;
            s.ok[i] = 1;
        }
    }
    return s;
}

/// ZNCC of two views' samples over the points valid in both.
bool pair_zncc(const FaceSamples& a, const FaceSamples& b, double* out) {
    std::vector<double> va;
    std::vector<double> vb;
    for (std::size_t i = 0; i < a.value.size(); ++i) {
        if (a.ok[i] != 0 && b.ok[i] != 0) {
            va.push_back(a.value[i]);
            vb.push_back(b.value[i]);
        }
    }
    return zncc_of(va.data(), vb.data(), va.size(), out);
}

void refine_face(const ZnccState& st, std::size_t face, std::vector<FaceCandidate>& cands) {
    const std::size_t n = cands.size();

    // View-angle factor per candidate.
    const Eigen::Vector3i& idx = st.mesh->faces[face];
    const Eigen::Vector3d& pa = st.mesh->vertices[static_cast<std::size_t>(idx[0])];
    const Eigen::Vector3d& pb = st.mesh->vertices[static_cast<std::size_t>(idx[1])];
    const Eigen::Vector3d& pc = st.mesh->vertices[static_cast<std::size_t>(idx[2])];
    const Eigen::Vector3d cross = (pb - pa).cross(pc - pa);
    const double clen = cross.norm();
    const Eigen::Vector3d normal = clen > 0.0 ? Eigen::Vector3d(cross / clen) : Eigen::Vector3d::Zero();
    const Eigen::Vector3d centroid = (pa + pb + pc) / 3.0;

    std::vector<double> cosines(n, 1.0);
    for (std::size_t k = 0; k < n; ++k) {
        const TexView& v = (*st.views)[static_cast<std::size_t>(cands[k].view)];
        const Eigen::Vector3d to_cam = -(v.R.transpose() * v.t) - centroid;
        const double d = to_cam.norm();
        cosines[k] = d > 0.0 ? std::max(0.0, normal.dot(to_cam) / d) : 0.0;
    }

    // Photoconsistency per candidate (negative = not measurable).
    std::vector<double> consistency(n, -1.0);
    if (n >= 2) {
        std::vector<FaceSamples> samples;
        samples.reserve(n);
        for (std::size_t k = 0; k < n; ++k) {
            samples.push_back(sample_face(st, face, static_cast<std::size_t>(cands[k].view)));
        }
        // Reference order: largest projected area first, ties to lower view index.
        std::vector<std::size_t> order(n);
        for (std::size_t k = 0; k < n; ++k) {
            order[k] = k;
        }
        std::stable_sort(order.begin(), order.end(), [&cands](std::size_t x, std::size_t y) {
            return cands[x].quality > cands[y].quality;
        });
        const std::size_t max_refs = static_cast<std::size_t>(st.options.max_references);
        for (std::size_t k = 0; k < n; ++k) {
            double sum = 0.0;
            int count = 0;
            std::size_t used = 0;
            for (std::size_t r : order) {
                if (r == k) {
                    continue;
                }
                if (used >= max_refs) {
                    break;
                }
                ++used;
                double z = 0.0;
                if (pair_zncc(samples[k], samples[r], &z)) {
                    sum += z;
                    ++count;
                }
            }
            if (count > 0) {
                consistency[k] = std::min(1.0, std::max(0.0, sum / static_cast<double>(count)));
            }
        }
    }

    // Drop measurably inconsistent candidates, but only when some candidate
    // remains that is either consistent enough or not measurable.
    bool any_kept = false;
    for (std::size_t k = 0; k < n; ++k) {
        if (consistency[k] < 0.0 || consistency[k] >= st.options.min_zncc) {
            any_kept = true;
        }
    }
    std::vector<FaceCandidate> out;
    out.reserve(n);
    for (std::size_t k = 0; k < n; ++k) {
        const bool measured = consistency[k] >= 0.0;
        if (any_kept && measured && consistency[k] < st.options.min_zncc) {
            continue;
        }
        FaceCandidate c = cands[k];
        c.quality = c.quality * cosines[k] * (measured ? consistency[k] : 1.0);
        out.push_back(c);
    }
    cands.swap(out);
}

}  // namespace

bool zncc_of(const double* a, const double* b, std::size_t n, double* out) {
    if (n < 3) {
        return false;
    }
    double ma = 0.0;
    double mb = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        ma += a[i];
        mb += b[i];
    }
    ma /= static_cast<double>(n);
    mb /= static_cast<double>(n);
    double saa = 0.0;
    double sbb = 0.0;
    double sab = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double da = a[i] - ma;
        const double db = b[i] - mb;
        saa += da * da;
        sbb += db * db;
        sab += da * db;
    }
    const double nn = static_cast<double>(n);
    // Standard deviation below one grey level: too flat to correlate.
    if (!(saa >= nn) || !(sbb >= nn)) {
        return false;
    }
    *out = std::min(1.0, std::max(-1.0, sab / std::sqrt(saa * sbb)));
    return true;
}

CandidateRefiner make_zncc_refiner(const Mesh& mesh, const std::vector<TexView>& views,
                                   const ZnccOptions& options) {
    if (options.grid < 2 || options.grid > 16) {
        throw ValueError("zncc: grid must be between 2 and 16");
    }
    if (!(options.min_zncc >= 0.0 && options.min_zncc <= 1.0)) {
        throw ValueError("zncc: min_zncc must be between 0 and 1");
    }
    if (options.max_references < 1) {
        throw ValueError("zncc: max_references must be >= 1");
    }
    auto state = std::make_shared<ZnccState>();
    state->mesh = &mesh;
    state->views = &views;
    state->options = options;
    state->lattice = make_lattice(options.grid);
    for (const TexView& v : views) {
        if (v.image == nullptr) {
            throw ValueError("zncc: view has a null image");
        }
        state->params.push_back(pack_calibration(v.calibration));
    }
    return [state](std::size_t face, std::vector<FaceCandidate>& cands) {
        refine_face(*state, face, cands);
    };
}

}  // namespace alphashape::texturing
