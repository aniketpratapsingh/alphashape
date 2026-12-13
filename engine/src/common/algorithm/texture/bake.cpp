// Texture baking implementation. See bake.hpp for the interface contract.
//
// Pipeline (Waechter et al. 2014 family, simplified to a single texture page
// with global multiplicative per-view gains):
//
//   1. validate  - mesh/uv/face-view/view-list consistency, else ValueError
//   2. texel map - which face covers each texel, plus its uv barycentrics
//   3. gains     - per-view per-channel multiplicative colour gains, derived
//                  from mesh edges joining two faces assigned to different
//                  best views (computed BEFORE the colour pass)
//   4. colour    - sample the chosen view(s) per texel (mosaic / average)
//   5. holes     - fill in-chart texels no view covered, from their neighbours
//   6. dilation  - grow chart colour outward into the page gutter
//
// Per-texel colouring is the parallel loop (independent per texel); anything
// touching shared state (the texel map, the gain solve, the Jacobi fills) stays
// serial, so the output is a pure function of the inputs and bit-identical
// across thread counts.

#include "common/algorithm/texture/bake.hpp"

#include "common/algorithm/texture/bake_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/Geometry>

#include "base/utils/error.hpp"
#include "common/algorithm/texture/bake_gpu.hpp"
#include "common/algorithm/texture/focus_filter.hpp"
#include "common/algorithm/texture/ghosting.hpp"
#include "common/algorithm/texture/pyramid.hpp"
#include "common/algorithm/texture/radiometry.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape::texturing {
namespace {

// Barycentric acceptance tolerance for the texel-inside-triangle test, matched
// to the rasteriser's fill rule so the baker's chart footprint lines up with
// the one the packer padded.
constexpr double kBaryEps = 1e-6;
// A sample at or behind the camera plane is unusable.
constexpr double kDepthEps = 1e-9;
// Channels at or below this in BOTH views are skipped in the gain solve, so the
// log of sensor noise in a near-black texel cannot drive the fit.
constexpr double kDarkGate = 8.0;
// Channels at or above this in EITHER view are skipped by the affine solve.
constexpr double kSaturationGate = 247.0;
constexpr double kGainMin = 0.5;
constexpr double kGainMax = 2.0;
/// Huber threshold for the gain equations, in log units (~10% disagreement).
constexpr double kGainHuber = 0.10;
/// Reweighting sweeps for the gain fit. Fixed, so the result does not depend on
/// a convergence test.
constexpr int kGainIterations = 8;
// Below this camera-to-surface distance the inverse-square average weight blows
// up; such a degenerate sample is dropped instead.
constexpr double kMinViewDistance = 1e-6;

/// Which face covers a texel, and the uv barycentrics of the texel centre in
/// that face. face == -1 means the texel lies in no chart.
struct TexelRef {
    std::int32_t face = -1;
    float b[3] = {0.0F, 0.0F, 0.0F};
};

/// A TexView with its derived geometry hoisted out of the inner loops.
struct PreparedView {
    const Image* image = nullptr;
    Calibration calibration;
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
    Eigen::Vector3d C = Eigen::Vector3d::Zero();
    double params[alphashape::kCalibrationParamCount] = {};
};

/// Bilinear sample of an 8-bit image. (sx, sy) are pixel coordinates whose
/// origin is the CENTRE of the top-left pixel (0,0); i.e. a projected pixel px
/// is sampled at px - 0.5. One-channel images replicate their value to RGB.
/// Returns false only for an unusable image (empty or an unexpected channel
/// count); the coordinate itself is clamped to the image.
bool sample_image(const Image& img, double sx, double sy, double out[3]) {
    if (img.empty() || img.width() <= 0 || img.height() <= 0) {
        return false;
    }
    const int nc = img.channels();
    if (nc != 1 && nc != 3) {
        return false;
    }
    const int w = img.width();
    const int h = img.height();
    const double maxx = static_cast<double>(w - 1);
    const double maxy = static_cast<double>(h - 1);
    const double cx = std::clamp(sx, 0.0, maxx);
    const double cy = std::clamp(sy, 0.0, maxy);
    const int x0 = std::min(static_cast<int>(std::floor(cx)), w - 1);
    const int y0 = std::min(static_cast<int>(std::floor(cy)), h - 1);
    const int x1 = std::min(x0 + 1, w - 1);
    const int y1 = std::min(y0 + 1, h - 1);
    const double fx = cx - static_cast<double>(x0);
    const double fy = cy - static_cast<double>(y0);
    for (int c = 0; c < 3; ++c) {
        const int sc = (nc == 1) ? 0 : c;
        const double v00 = static_cast<double>(img.at(x0, y0, sc));
        const double v10 = static_cast<double>(img.at(x1, y0, sc));
        const double v01 = static_cast<double>(img.at(x0, y1, sc));
        const double v11 = static_cast<double>(img.at(x1, y1, sc));
        const double top = v00 + (v10 - v00) * fx;
        const double bot = v01 + (v11 - v01) * fx;
        out[c] = top + (bot - top) * fy;
    }
    return true;
}

/// Project a world-space surface point into `view` and sample its photograph.
/// Returns false when the point is behind the camera, projects off the sensor,
/// or the image itself is unusable — i.e. when there is simply no sample.
bool sample_prepared(const PreparedView& view, const Eigen::Vector3d& X, double out[3]) {
    const Eigen::Vector3d p_cam = view.R * X + view.t;
    if (p_cam.z() <= kDepthEps) {
        return false;
    }
    double pixel[2] = {0.0, 0.0};
    if (!try_project_point<double>(view.calibration.type, view.calibration.width,
                                   view.calibration.height, view.params, p_cam.data(),
                                   pixel)) {
        return false;
    }
    const double maxx = static_cast<double>(view.calibration.width) - 1.0;
    const double maxy = static_cast<double>(view.calibration.height) - 1.0;
    if (pixel[0] < 0.0 || pixel[0] > maxx || pixel[1] < 0.0 || pixel[1] > maxy) {
        return false;
    }
    if (view.image == nullptr) {
        return false;
    }
    return sample_image(*view.image, pixel[0] - 0.5, pixel[1] - 0.5, out);
}

/// Project `X` into `view`; false when it is behind the camera or off the sensor.
bool project_view(const PreparedView& view, const Eigen::Vector3d& X, double pixel[2]) {
    const Eigen::Vector3d p_cam = view.R * X + view.t;
    if (p_cam.z() <= kDepthEps) {
        return false;
    }
    if (!try_project_point<double>(view.calibration.type, view.calibration.width,
                                   view.calibration.height, view.params, p_cam.data(), pixel)) {
        return false;
    }
    const double maxx = static_cast<double>(view.calibration.width) - 1.0;
    const double maxy = static_cast<double>(view.calibration.height) - 1.0;
    return !(pixel[0] < 0.0 || pixel[0] > maxx || pixel[1] < 0.0 || pixel[1] > maxy);
}

/// Four surface points around a texel centre, at +-0.25 texel in u and v
/// (order: -u-v, +u-v, -u+v, +u+v), used for 2x2 supersampling.
struct TexelTaps {
    Eigen::Vector3d X[4];
};

/// Surface points of the four taps of texel (i, j) of face `f`. Barycentrics are
/// clamped to the triangle and renormalised so a tap never leaves its face.
TexelTaps make_taps(const Mesh& mesh, int f, int i, int j, int size) {
    const Eigen::Vector3i& uvt = mesh.uv_faces[static_cast<std::size_t>(f)];
    const Eigen::Vector3i& tri = mesh.faces[static_cast<std::size_t>(f)];
    Eigen::Vector2d u[3];
    Eigen::Vector3d P[3];
    for (std::size_t k = 0; k < 3; ++k) {
        const Eigen::Vector2f& uv = mesh.uvs[static_cast<std::size_t>(uvt[static_cast<int>(k)])];
        u[k] = Eigen::Vector2d(static_cast<double>(uv.x()), static_cast<double>(uv.y()));
        P[k] = mesh.vertices[static_cast<std::size_t>(tri[static_cast<int>(k)])];
    }
    const double area = (u[1].x() - u[0].x()) * (u[2].y() - u[0].y()) -
                        (u[2].x() - u[0].x()) * (u[1].y() - u[0].y());
    const double s = static_cast<double>(size);
    TexelTaps taps;
    for (int k = 0; k < 4; ++k) {
        const double ox = (k & 1) ? 0.25 : -0.25;
        const double oy = (k & 2) ? 0.25 : -0.25;
        const double px = (static_cast<double>(i) + 0.5 + ox) / s;
        const double py = (static_cast<double>(j) + 0.5 + oy) / s;
        double w0 = ((u[1].x() - px) * (u[2].y() - py) - (u[2].x() - px) * (u[1].y() - py)) / area;
        double w1 = ((u[2].x() - px) * (u[0].y() - py) - (u[0].x() - px) * (u[2].y() - py)) / area;
        double w2 = 1.0 - w0 - w1;
        w0 = std::max(w0, 0.0);
        w1 = std::max(w1, 0.0);
        w2 = std::max(w2, 0.0);
        const double sum = w0 + w1 + w2;
        taps.X[k] = (w0 * P[0] + w1 * P[1] + w2 * P[2]) / sum;
    }
    return taps;
}

/// Like sample_prepared, plus optional 2x2 supersampling and the image-border
/// taper. With `taps == nullptr` the colour is exactly sample_prepared's. With
/// taps, the four tap samples are averaged when the texel's footprint spans more
/// than one source pixel. `taper` (if given) receives a weight in (0, 1] that
/// falls to a small floor at the image border.
bool sample_prepared_aa(const PreparedView& view, const Eigen::Vector3d& X, const TexelTaps* taps,
                        double out[3], double* taper = nullptr) {
    double p0[2] = {0.0, 0.0};
    if (!project_view(view, X, p0) || view.image == nullptr ||
        !sample_image(*view.image, p0[0] - 0.5, p0[1] - 0.5, out)) {
        return false;
    }
    if (taper != nullptr) {
        const double maxx = static_cast<double>(view.calibration.width) - 1.0;
        const double maxy = static_cast<double>(view.calibration.height) - 1.0;
        const double d = std::min(std::min(p0[0], maxx - p0[0]), std::min(p0[1], maxy - p0[1]));
        const double ramp = std::max(1.0, 0.05 * std::min(maxx, maxy));
        *taper = std::clamp(d / ramp, 1e-3, 1.0);
    }
    if (taps == nullptr) {
        return true;
    }
    double p[4][2];
    for (int k = 0; k < 4; ++k) {
        if (!project_view(view, taps->X[k], p[k])) {
            return true;  // a tap left the sensor: keep the centre sample
        }
    }
    // Each pair of taps is half a texel apart, so these sums are the full-texel
    // steps along u (dxx, dxy) and v (dyx, dyy) in source pixels.
    const double dxx = p[1][0] + p[3][0] - p[0][0] - p[2][0];
    const double dxy = p[1][1] + p[3][1] - p[0][1] - p[2][1];
    const double dyx = p[2][0] + p[3][0] - p[0][0] - p[1][0];
    const double dyy = p[2][1] + p[3][1] - p[0][1] - p[1][1];
    const double area = std::abs(dxx * dyy - dxy * dyx);
    if (area <= 1.0) {
        return true;
    }
    double acc[3] = {0.0, 0.0, 0.0};
    for (int k = 0; k < 4; ++k) {
        double t[3];
        if (!sample_image(*view.image, p[k][0] - 0.5, p[k][1] - 0.5, t)) {
            return true;
        }
        for (int c = 0; c < 3; ++c) {
            acc[c] += t[c];
        }
    }
    for (int c = 0; c < 3; ++c) {
        out[c] = acc[c] * 0.25;
    }
    return true;
}

/// Per-texel view rejection: drops out-of-focus and ghost samples (see
/// focus_filter.hpp and ghosting.hpp). Built once per bake; read-only afterwards.
struct ViewFilter {
    bool focus = false;
    bool ghost = false;
    GhostOptions ghost_options;
    std::vector<FocusMap> focus_maps;  ///< per view, when `focus`
    std::vector<Image> coarse;         ///< per view box-downsampled photo, when `ghost`
};

ViewFilter build_view_filter(const std::vector<PreparedView>& views, const BakeOptions& options) {
    ViewFilter f;
    f.focus = options.out_of_focus_filter;
    f.ghost = options.remove_ghosts;
    f.ghost_options.threshold = options.ghost_threshold;
    if (f.focus) {
        f.focus_maps.reserve(views.size());
        for (const PreparedView& v : views) {
            f.focus_maps.push_back(v.image != nullptr ? compute_focus_map(*v.image) : FocusMap{});
        }
    }
    if (f.ghost && f.ghost_options.coarse_factor > 1) {
        f.coarse.reserve(views.size());
        for (const PreparedView& v : views) {
            f.coarse.push_back(v.image != nullptr
                                   ? box_downsample(*v.image, f.ghost_options.coarse_factor)
                                   : Image{});
        }
    }
    return f;
}

/// The views of `vis` that stay at surface point X: those that project onto
/// their photograph, are in focus there (when the focus filter is on) and agree
/// with the other views' colours (when ghost removal is on). Each rejection is
/// undone for a texel where it would leave no view. Order is kept.
std::vector<int> filter_views(const ViewFilter& filter, const std::vector<PreparedView>& views,
                              const std::vector<int>& vis, const Eigen::Vector3d& X,
                              const std::vector<std::array<double, 3>>& gains,
                              bool color_correction) {
    std::vector<int> kept;
    std::vector<std::array<double, 2>> pixels;
    for (int v : vis) {
        double p[2] = {0.0, 0.0};
        if (!project_view(views[static_cast<std::size_t>(v)], X, p)) {
            continue;
        }
        kept.push_back(v);
        pixels.push_back({p[0], p[1]});
    }
    if (filter.focus && kept.size() > 1) {
        std::vector<int> sharp;
        std::vector<std::array<double, 2>> sharp_px;
        for (std::size_t k = 0; k < kept.size(); ++k) {
            if (filter.focus_maps[static_cast<std::size_t>(kept[k])].sharp_at(pixels[k][0],
                                                                              pixels[k][1])) {
                sharp.push_back(kept[k]);
                sharp_px.push_back(pixels[k]);
            }
        }
        if (!sharp.empty()) {
            kept = std::move(sharp);
            pixels = std::move(sharp_px);
        }
    }
    if (filter.ghost && kept.size() >= static_cast<std::size_t>(filter.ghost_options.min_views)) {
        std::vector<ColourSample> fine(kept.size());
        std::vector<ColourSample> coarse;
        if (!filter.coarse.empty()) {
            coarse.resize(kept.size());
        }
        bool ok = true;
        for (std::size_t k = 0; k < kept.size() && ok; ++k) {
            const std::size_t v = static_cast<std::size_t>(kept[k]);
            double a[3];
            ok = sample_image(*views[v].image, pixels[k][0] - 0.5, pixels[k][1] - 0.5, a);
            if (ok && !coarse.empty()) {
                const double cf = static_cast<double>(filter.ghost_options.coarse_factor);
                double b[3];
                ok = sample_image(filter.coarse[v], pixels[k][0] / cf - 0.5, pixels[k][1] / cf - 0.5,
                                  b);
                for (std::size_t c = 0; c < 3 && ok; ++c) {
                    coarse[k][c] = b[c];
                }
            }
            for (std::size_t c = 0; c < 3 && ok; ++c) {
                const double g = color_correction ? gains[v][c] : 1.0;
                fine[k][c] = a[c] * g;
                if (!coarse.empty()) {
                    coarse[k][c] *= g;
                }
            }
        }
        if (ok) {
            const std::vector<std::uint8_t> flags = ghost_flags(fine, coarse, filter.ghost_options);
            std::vector<int> clean;
            for (std::size_t k = 0; k < kept.size(); ++k) {
                if (flags[k] == 0) {
                    clean.push_back(kept[k]);
                }
            }
            if (!clean.empty()) {
                kept = std::move(clean);
            }
        }
    }
    return kept;
}

/// Outward unit normal of face `f` (faces are CCW seen from outside).
Eigen::Vector3d face_normal(const Mesh& mesh, int f) {
    const Eigen::Vector3i& tri = mesh.faces[static_cast<std::size_t>(f)];
    const Eigen::Vector3d& a = mesh.vertices[static_cast<std::size_t>(tri[0])];
    const Eigen::Vector3d& b = mesh.vertices[static_cast<std::size_t>(tri[1])];
    const Eigen::Vector3d& c = mesh.vertices[static_cast<std::size_t>(tri[2])];
    Eigen::Vector3d n = (b - a).cross(c - a);
    const double len = n.norm();
    if (len > 1e-15) {
        n /= len;
    }
    return n;
}

std::vector<PreparedView> prepare_views(const std::vector<TexView>& views) {
    std::vector<PreparedView> out;
    out.reserve(views.size());
    for (const TexView& v : views) {
        PreparedView p;
        p.image = v.image;
        p.calibration = v.calibration;
        p.R = v.R;
        p.t = v.t;
        p.C = -v.R.transpose() * v.t;  // camera centre: C = -R^T t
        p.params[0] = v.calibration.f;
        p.params[1] = v.calibration.cx;
        p.params[2] = v.calibration.cy;
        p.params[3] = v.calibration.b1;
        p.params[4] = v.calibration.b2;
        p.params[5] = v.calibration.k1;
        p.params[6] = v.calibration.k2;
        p.params[7] = v.calibration.k3;
        p.params[8] = v.calibration.k4;
        p.params[9] = v.calibration.p1;
        p.params[10] = v.calibration.p2;
        p.params[11] = v.calibration.p3;
        p.params[12] = v.calibration.p4;
        out.push_back(p);
    }
    return out;
}

}  // namespace

BlendingMode parse_blending_mode(const std::string& text) {
    if (text == "mosaic") {
        return BlendingMode::Mosaic;
    }
    if (text == "average") {
        return BlendingMode::Average;
    }
    if (text == "disabled") {
        return BlendingMode::Disabled;
    }
    if (text == "natural") {
        return BlendingMode::Natural;
    }
    if (text == "min") {
        return BlendingMode::Min;
    }
    if (text == "max") {
        return BlendingMode::Max;
    }
    throw ValueError("parse_blending_mode: unknown blending mode '" + text + "'");
}

std::string to_string(BlendingMode mode) {
    switch (mode) {
        case BlendingMode::Mosaic:
            return "mosaic";
        case BlendingMode::Average:
            return "average";
        case BlendingMode::Disabled:
            return "disabled";
        case BlendingMode::Natural:
            return "natural";
        case BlendingMode::Min:
            return "min";
        case BlendingMode::Max:
            return "max";
    }
    throw ValueError("to_string: unknown blending mode");
}

namespace {

void validate_inputs(const Mesh& mesh, const std::vector<TexView>& views,
                     const FaceViews& face_views, int texture_size,
                     const BakeOptions& options) {
    const std::size_t nf = mesh.faces.size();
    if (mesh.uv_faces.size() != nf) {
        throw ValueError("bake_texture: uv_faces size does not match faces");
    }
    for (std::size_t f = 0; f < nf; ++f) {
        const Eigen::Vector3i& uv = mesh.uv_faces[f];
        for (int k = 0; k < 3; ++k) {
            const int idx = uv[k];
            if (idx < 0 || static_cast<std::size_t>(idx) >= mesh.uvs.size()) {
                throw ValueError("bake_texture: uv index out of range");
            }
        }
    }
    if (texture_size < 16) {
        throw ValueError("bake_texture: texture_size must be at least 16");
    }
    if (face_views.best.size() != nf || face_views.visible.size() != nf) {
        throw ValueError("bake_texture: face_views size does not match faces");
    }
    for (std::size_t f = 0; f < nf; ++f) {
        for (int vis : face_views.visible[f]) {
            if (vis < 0 || static_cast<std::size_t>(vis) >= views.size()) {
                throw ValueError("bake_texture: face_views.visible references an unknown view");
            }
        }
        const int b = face_views.best[f];
        if (b < -1 || (b >= 0 && static_cast<std::size_t>(b) >= views.size())) {
            throw ValueError("bake_texture: face_views.best references an unknown view");
        }
    }
    for (const TexView& v : views) {
        if (v.image == nullptr) {
            throw ValueError("bake_texture: a view has a null image");
        }
        if (v.image->width() != v.calibration.width || v.image->height() != v.calibration.height) {
            throw ValueError("bake_texture: a view image size does not match its calibration");
        }
    }
    if (options.dilation_px < 0) {
        throw ValueError("bake_texture: dilation_px must not be negative");
    }
    if (!(options.sharpening >= 0.0F && options.sharpening <= 1.0F)) {
        throw ValueError("bake_texture: sharpening must be within [0, 1]");
    }
    if (!(options.ghost_threshold > 0.0F && options.ghost_threshold <= 1.0F)) {
        throw ValueError("bake_texture: ghost_threshold must be within (0, 1]");
    }
}

/// Stage 2: rasterise each face's uv triangle into the texels of `win`. Serial
/// and in face-id order, so the map is deterministic and the lowest-id face wins
/// a shared texel. Texel (i,j) centre lives at ((i+0.5)/S, (j+0.5)/S) with v
/// down. The map is indexed (j - y0) * w + (i - x0). `faces` (ascending ids)
/// restricts the rasterised faces; null means every face. A face outside the
/// window claims no texel in it, so a window's map equals the same rectangle of
/// the whole-page map as long as `faces` holds every face reaching the window.
std::vector<TexelRef> build_texel_map(const Mesh& mesh, const detail::TexelWindow& win,
                                      const std::vector<int>* faces) {
    const int size = win.size;
    std::vector<TexelRef> map(win.count());
    const double s = static_cast<double>(size);
    const std::size_t face_total = faces != nullptr ? faces->size() : mesh.faces.size();
    for (std::size_t fi = 0; fi < face_total; ++fi) {
        const std::size_t f = faces != nullptr ? static_cast<std::size_t>((*faces)[fi]) : fi;
        const Eigen::Vector3i& tri = mesh.uv_faces[f];
        const Eigen::Vector2d u0(mesh.uvs[static_cast<std::size_t>(tri[0])].x(),
                                 mesh.uvs[static_cast<std::size_t>(tri[0])].y());
        const Eigen::Vector2d u1(mesh.uvs[static_cast<std::size_t>(tri[1])].x(),
                                 mesh.uvs[static_cast<std::size_t>(tri[1])].y());
        const Eigen::Vector2d u2(mesh.uvs[static_cast<std::size_t>(tri[2])].x(),
                                 mesh.uvs[static_cast<std::size_t>(tri[2])].y());
        const double area = (u1.x() - u0.x()) * (u2.y() - u0.y()) -
                            (u2.x() - u0.x()) * (u1.y() - u0.y());
        if (std::abs(area) < 1e-20) {
            continue;
        }
        const double minu = std::min({u0.x(), u1.x(), u2.x()});
        const double maxu = std::max({u0.x(), u1.x(), u2.x()});
        const double minv = std::min({u0.y(), u1.y(), u2.y()});
        const double maxv = std::max({u0.y(), u1.y(), u2.y()});
        int i0 = static_cast<int>(std::floor(minu * s - 0.5));
        int i1 = static_cast<int>(std::ceil(maxu * s - 0.5));
        int j0 = static_cast<int>(std::floor(minv * s - 0.5));
        int j1 = static_cast<int>(std::ceil(maxv * s - 0.5));
        i0 = std::max(i0, win.x0);
        j0 = std::max(j0, win.y0);
        i1 = std::min(i1, win.x0 + win.w - 1);
        j1 = std::min(j1, win.y0 + win.h - 1);
        for (int j = j0; j <= j1; ++j) {
            for (int i = i0; i <= i1; ++i) {
                const std::size_t ti = static_cast<std::size_t>(j - win.y0) *
                                           static_cast<std::size_t>(win.w) +
                                       static_cast<std::size_t>(i - win.x0);
                if (map[ti].face != -1) {
                    continue;  // an earlier (lower-id) face already claimed this texel
                }
                const double px = (static_cast<double>(i) + 0.5) / s;
                const double py = (static_cast<double>(j) + 0.5) / s;
                const double w0 = ((u1.x() - px) * (u2.y() - py) - (u2.x() - px) * (u1.y() - py)) / area;
                const double w1 = ((u2.x() - px) * (u0.y() - py) - (u0.x() - px) * (u2.y() - py)) / area;
                const double w2 = 1.0 - w0 - w1;
                if (w0 < -kBaryEps || w1 < -kBaryEps || w2 < -kBaryEps) {
                    continue;
                }
                map[ti].face = static_cast<std::int32_t>(f);
                map[ti].b[0] = static_cast<float>(w0);
                map[ti].b[1] = static_cast<float>(w1);
                map[ti].b[2] = static_cast<float>(w2);
            }
        }
    }
    return map;
}

/// Stage 4 (runs before stage 3): per-view, per-channel multiplicative gains.
///
/// For every mesh edge shared by two faces whose best views differ (a != b,
/// both real), the two views are sampled at the edge midpoint and at the 1/4
/// and 3/4 points. Each channel where both samples clear kDarkGate contributes
/// an equation  gamma_a - gamma_b = log(c_b) - log(c_a)  in the log-gains.
/// We solve min sum(w eq^2) + mu sum(gamma^2) with a small Tikhonov weight mu
/// that keeps the gains near 1 (so a mesh seen by only one view is a no-op).
/// Dense normal equations (views are at most a few hundred) solved per channel
/// with a fixed Eigen LDLT; gains are clamped to [0.5, 2].
///
/// The weights make the fit robust. Most equations say "these two views agree
/// to a percent", but a minority are dominated by something other than
/// exposure -- a sample that landed on a silhouette, a grazing view, or the
/// parallax of the fused surface against the photograph. With unit weights
/// those pull the gains ~3% off 1.0 on a scene that has NO exposure differences
/// at all (the seq fixture is rendered from one albedo field), and the mosaic
/// page then disagrees with the photographs measurably more than the
/// un-corrected page does. Iteratively reweighted least squares with a Huber
/// weight keeps the large-residual equations from steering the fit: on the seq
/// fixture the recovered gains land within a fraction of a percent of 1.0,
/// while a genuinely darkened view (test_bake ColorCorrectionLevelsViews) still
/// moves. kGainHuber is in log units: 0.10 is ~10% disagreement.
std::vector<std::array<double, 3>> solve_gains(const Mesh& mesh,
                                               const std::vector<PreparedView>& views,
                                               const FaceViews& face_views) {
    const std::size_t nv = views.size();
    std::vector<std::array<double, 3>> gains(nv, {1.0, 1.0, 1.0});
    if (nv == 0) {
        return gains;
    }

    // Accumulate the continuity equations per channel, keyed by (a,b).
    struct Eq {
        int a;
        int b;
        double dc[3];
    };
    std::vector<Eq> eqs;
    std::map<std::pair<int, int>, std::array<int, 2>> edge_owner;  // edge -> two faces
    const std::size_t nf = mesh.faces.size();
    for (std::size_t f = 0; f < nf; ++f) {
        const Eigen::Vector3i& tri = mesh.faces[f];
        const int v[3] = {tri[0], tri[1], tri[2]};
        for (int k = 0; k < 3; ++k) {
            const int e0 = v[k];
            const int e1 = v[(k + 1) % 3];
            const std::pair<int, int> key = std::minmax(e0, e1);
            auto it = edge_owner.find(key);
            if (it == edge_owner.end()) {
                edge_owner.emplace(key, std::array<int, 2>{static_cast<int>(f), -1});
            } else if (it->second[1] == -1 && it->second[0] != static_cast<int>(f)) {
                it->second[1] = static_cast<int>(f);
            }
        }
    }

    for (const auto& entry : edge_owner) {
        const int f0 = entry.second[0];
        const int f1 = entry.second[1];
        if (f1 < 0) {
            continue;
        }
        const int a = face_views.best[static_cast<std::size_t>(f0)];
        const int b = face_views.best[static_cast<std::size_t>(f1)];
        if (a < 0 || b < 0 || a == b) {
            continue;
        }
        const Eigen::Vector3d& va = mesh.vertices[static_cast<std::size_t>(entry.first.first)];
        const Eigen::Vector3d& vb = mesh.vertices[static_cast<std::size_t>(entry.first.second)];
        for (double t : {0.25, 0.5, 0.75}) {
            const Eigen::Vector3d X = va + (vb - va) * t;
            double ca[3] = {0.0, 0.0, 0.0};
            double cb[3] = {0.0, 0.0, 0.0};
            if (!sample_prepared(views[static_cast<std::size_t>(a)], X, ca) ||
                !sample_prepared(views[static_cast<std::size_t>(b)], X, cb)) {
                continue;
            }
            Eq eq;
            eq.a = a;
            eq.b = b;
            for (int c = 0; c < 3; ++c) {
                eq.dc[c] = (ca[c] > kDarkGate && cb[c] > kDarkGate)
                               ? std::log(cb[c]) - std::log(ca[c])
                               : 0.0;
            }
            eqs.push_back(eq);
        }
    }

    if (eqs.empty()) {
        return gains;
    }
    const double mu = 0.1 * (static_cast<double>(eqs.size()) / static_cast<double>(nv));
    for (int c = 0; c < 3; ++c) {
        // Iteratively reweighted least squares: solve with unit weights, then
        // reweight each equation by the Huber function of its residual and
        // solve again. Every sweep rebuilds the same normal equations from the
        // same equations in the same order, so the result is deterministic.
        std::vector<double> weight(eqs.size(), 1.0);
        Eigen::VectorXd gamma = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(nv));
        for (int sweep = 0; sweep < kGainIterations; ++sweep) {
            Eigen::MatrixXd A = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(nv),
                                                      static_cast<Eigen::Index>(nv));
            Eigen::VectorXd rhs = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(nv));
            for (std::size_t e = 0; e < eqs.size(); ++e) {
                const Eq& eq = eqs[e];
                const auto ia = static_cast<Eigen::Index>(eq.a);
                const auto ib = static_cast<Eigen::Index>(eq.b);
                const double w = weight[e];
                A(ia, ia) += w;
                A(ib, ib) += w;
                A(ia, ib) -= w;
                A(ib, ia) -= w;
                rhs(ia) += w * eq.dc[c];
                rhs(ib) -= w * eq.dc[c];
            }
            for (std::size_t v = 0; v < nv; ++v) {
                A(static_cast<Eigen::Index>(v), static_cast<Eigen::Index>(v)) += mu;
            }
            gamma = A.ldlt().solve(rhs);
            if (sweep + 1 == kGainIterations) {
                break;  // the last solve is the answer; no weights needed
            }
            for (std::size_t e = 0; e < eqs.size(); ++e) {
                const Eq& eq = eqs[e];
                const double residual = (gamma[static_cast<Eigen::Index>(eq.a)] -
                                         gamma[static_cast<Eigen::Index>(eq.b)]) -
                                        eq.dc[c];
                const double magnitude = std::abs(residual);
                weight[e] = magnitude <= kGainHuber ? 1.0 : kGainHuber / magnitude;
            }
        }
        for (std::size_t v = 0; v < nv; ++v) {
            const double g = std::exp(gamma[static_cast<Eigen::Index>(v)]);
            gains[v][static_cast<std::size_t>(c)] = std::clamp(g, kGainMin, kGainMax);
        }
    }
    return gains;
}

/// Affine alternative to solve_gains: per-view, per-channel gain and offset from
/// RANSAC-filtered readings of the same surface points in the face's best view
/// and every other view that sees the face (centroid plus three interior
/// points per face). Channels where either reading is near black or saturated
/// are skipped so clipped pixels do not bend the line.
std::vector<ViewLevel> solve_levels(const Mesh& mesh, const std::vector<PreparedView>& views,
                                    const FaceViews& face_views, double tolerance) {
    const std::size_t nv = views.size();
    std::vector<ViewLevel> levels(nv);
    if (nv < 2) {
        return levels;
    }
    static const double kPoints[4][3] = {{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0},
                                         {0.6, 0.2, 0.2},
                                         {0.2, 0.6, 0.2},
                                         {0.2, 0.2, 0.6}};
    std::vector<RadiometrySample> samples[3];
    for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
        const int a = face_views.best[f];
        if (a < 0) {
            continue;
        }
        const Eigen::Vector3i& tri = mesh.faces[f];
        for (int b : face_views.visible[f]) {
            if (b == a || b < 0) {
                continue;
            }
            for (const auto& w : kPoints) {
                const Eigen::Vector3d X = w[0] * mesh.vertices[static_cast<std::size_t>(tri[0])] +
                                          w[1] * mesh.vertices[static_cast<std::size_t>(tri[1])] +
                                          w[2] * mesh.vertices[static_cast<std::size_t>(tri[2])];
                double ca[3] = {0.0, 0.0, 0.0};
                double cb[3] = {0.0, 0.0, 0.0};
                if (!sample_prepared(views[static_cast<std::size_t>(a)], X, ca) ||
                    !sample_prepared(views[static_cast<std::size_t>(b)], X, cb)) {
                    continue;
                }
                for (int c = 0; c < 3; ++c) {
                    if (ca[c] > kDarkGate && cb[c] > kDarkGate && ca[c] < kSaturationGate &&
                        cb[c] < kSaturationGate) {
                        RadiometrySample s;
                        s.a = a;
                        s.b = b;
                        s.ca = static_cast<float>(ca[c]);
                        s.cb = static_cast<float>(cb[c]);
                        samples[c].push_back(s);
                    }
                }
            }
        }
    }
    RadiometryOptions opts;
    opts.tolerance = tolerance;
    for (std::size_t c = 0; c < 3; ++c) {
        const std::vector<AffineLevel> solved = solve_radiometry(nv, samples[c], opts);
        for (std::size_t v = 0; v < nv; ++v) {
            levels[v].gain[c] = solved[v].gain;
            levels[v].offset[c] = solved[v].offset;
        }
    }
    return levels;
}

/// Stage 3: colour every in-chart texel. Independent per texel, so the loop is
/// the parallel one. Writes `colors` (linear 0..255 floats) and `colored` (a
/// texel is coloured once at least one usable sample was combined).
void colour_texels(const Mesh& mesh, const std::vector<PreparedView>& views,
                   const detail::FaceViewLookup& face_views, const std::vector<TexelRef>& map,
                   const std::vector<std::array<double, 3>>& gains,
                   const std::vector<std::array<double, 3>>& offsets,
                   const detail::TexelWindow& win, BlendingMode mode, bool color_correction,
                   bool anti_aliasing, const ViewFilter* filter,
                   std::vector<std::array<float, 3>>& colors,
                   std::vector<std::uint8_t>& colored) {
    const int size = win.size;
    for (int j = win.y0; j < win.y0 + win.h; ++j) {
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (int i = win.x0; i < win.x0 + win.w; ++i) {
            const std::size_t ti = static_cast<std::size_t>(j - win.y0) *
                                       static_cast<std::size_t>(win.w) +
                                   static_cast<std::size_t>(i - win.x0);
            const TexelRef& ref = map[ti];
            if (ref.face < 0) {
                continue;
            }
            const int f = ref.face;
            const Eigen::Vector3i& tri = mesh.faces[static_cast<std::size_t>(f)];
            Eigen::Vector3d X = static_cast<double>(ref.b[0]) *
                                    mesh.vertices[static_cast<std::size_t>(tri[0])] +
                                static_cast<double>(ref.b[1]) *
                                    mesh.vertices[static_cast<std::size_t>(tri[1])] +
                                static_cast<double>(ref.b[2]) *
                                    mesh.vertices[static_cast<std::size_t>(tri[2])];

            TexelTaps taps_storage;
            const TexelTaps* taps = nullptr;
            if (anti_aliasing) {
                taps_storage = make_taps(mesh, f, i, j, size);
                taps = &taps_storage;
            }

            // Mosaic and Disabled both take each face's single best view with no
            // cross-face blending; Disabled additionally forces the gain step
            // off, making it Mosaic with color_correction = false (see bake.hpp).
            // Only Average combines several views on a texel.
            if (mode == BlendingMode::Mosaic || mode == BlendingMode::Disabled) {
                int v = face_views.best(f);
                if (v < 0) {
                    continue;  // no best view: leave the texel as a hole
                }
                if (filter != nullptr) {
                    const std::vector<int> kept =
                        filter_views(*filter, views, face_views.visible(f),
                                     X, gains, color_correction && mode != BlendingMode::Disabled);
                    if (!kept.empty()) {
                        v = kept.front();
                    }
                }
                double samp[3] = {0.0, 0.0, 0.0};
                if (!sample_prepared_aa(views[static_cast<std::size_t>(v)], X, taps, samp)) {
                    continue;
                }
                const bool correct = color_correction && mode != BlendingMode::Disabled;
                for (int c = 0; c < 3; ++c) {
                    const double g = correct ? gains[static_cast<std::size_t>(v)][static_cast<std::size_t>(c)]
                                             : 1.0;
                    const double o = correct ? offsets[static_cast<std::size_t>(v)][static_cast<std::size_t>(c)]
                                             : 0.0;
                    colors[ti][static_cast<std::size_t>(c)] = static_cast<float>(samp[c] * g + o);
                }
                colored[ti] = 1;
            } else if (mode == BlendingMode::Min || mode == BlendingMode::Max) {
                std::vector<int> kept_views;
                if (filter != nullptr) {
                    kept_views = filter_views(*filter, views,
                                              face_views.visible(f), X,
                                              gains, color_correction);
                }
                const std::vector<int>& vis =
                    filter != nullptr ? kept_views : face_views.visible(f);
                const Eigen::Vector3d n = face_normal(mesh, f);
                const bool want_min = mode == BlendingMode::Min;
                double best[3] = {0.0, 0.0, 0.0};
                bool any = false;
                for (int v : vis) {
                    const PreparedView& pv = views[static_cast<std::size_t>(v)];
                    double samp[3] = {0.0, 0.0, 0.0};
                    if (!sample_prepared_aa(pv, X, taps, samp)) {
                        continue;
                    }
                    const Eigen::Vector3d d = pv.C - X;
                    const double dist2 = d.squaredNorm();
                    if (dist2 < kMinViewDistance * kMinViewDistance ||
                        n.dot(d / std::sqrt(dist2)) <= 0.0) {
                        continue;
                    }
                    for (int c = 0; c < 3; ++c) {
                        const double g =
                            color_correction ? gains[static_cast<std::size_t>(v)][static_cast<std::size_t>(c)] : 1.0;
                        const double o = color_correction
                                             ? offsets[static_cast<std::size_t>(v)][static_cast<std::size_t>(c)]
                                             : 0.0;
                        const double val = samp[c] * g + o;
                        if (!any || (want_min ? val < best[c] : val > best[c])) {
                            best[c] = val;
                        }
                    }
                    any = true;
                }
                if (any) {
                    for (int c = 0; c < 3; ++c) {
                        colors[ti][static_cast<std::size_t>(c)] = static_cast<float>(best[c]);
                    }
                    colored[ti] = 1;
                }
            } else {  // Average
                std::vector<int> kept_views;
                if (filter != nullptr) {
                    kept_views = filter_views(*filter, views,
                                              face_views.visible(f), X,
                                              gains, color_correction);
                }
                const std::vector<int>& vis =
                    filter != nullptr ? kept_views : face_views.visible(f);
                const Eigen::Vector3d n = face_normal(mesh, f);
                double acc[3] = {0.0, 0.0, 0.0};
                double wsum = 0.0;
                for (int v : vis) {
                    const PreparedView& pv = views[static_cast<std::size_t>(v)];
                    double samp[3] = {0.0, 0.0, 0.0};
                    if (!sample_prepared_aa(pv, X, taps, samp)) {
                        continue;
                    }
                    const Eigen::Vector3d d = pv.C - X;
                    const double dist2 = d.squaredNorm();
                    if (dist2 < kMinViewDistance * kMinViewDistance) {
                        continue;
                    }
                    const Eigen::Vector3d dir = d / std::sqrt(dist2);
                    const double cosang = n.dot(dir);
                    if (cosang <= 0.0) {
                        continue;
                    }
                    const double w = cosang / dist2;
                    wsum += w;
                    for (int c = 0; c < 3; ++c) {
                        const double g =
                            color_correction ? gains[static_cast<std::size_t>(v)][static_cast<std::size_t>(c)] : 1.0;
                        const double o = color_correction
                                             ? offsets[static_cast<std::size_t>(v)][static_cast<std::size_t>(c)]
                                             : 0.0;
                        acc[c] += w * samp[c] * g + w * o;  // same rounding as the gain-only form when o == 0
                    }
                }
                if (wsum > 1e-12) {
                    const double inv = 1.0 / wsum;
                    for (int c = 0; c < 3; ++c) {
                        colors[ti][static_cast<std::size_t>(c)] = static_cast<float>(acc[c] * inv);
                    }
                    colored[ti] = 1;
                }
            }
        }
    }
}

/// In the hole pass the victims are the uncoloured *in-chart* texels; in the
/// dilation pass they are the uncoloured *out-of-chart* ones. This is the test
/// used to decide whether a texel is a victim of the pass in progress.
bool is_victim(bool in_chart, bool victims_are_chart) {
    return in_chart == victims_are_chart;
}

/// One Jacobi pass: for every texel selected by `victims_are_chart`, average the
/// already-coloured 4-neighbours and stage the result. Returns the number of
/// texels that received a value. Deterministic (row-major, reads only the
/// pre-pass state, writes after the whole scan).
std::size_t jacobi_pass(const detail::TexelWindow& win, const std::vector<std::uint8_t>& colored,
                        const std::vector<std::array<float, 3>>& colors,
                        const std::vector<TexelRef>& map, bool victims_are_chart,
                        std::vector<std::array<float, 3>>& colors_out,
                        std::vector<std::uint8_t>& colored_out) {
    std::size_t changed = 0;
    for (int j = 0; j < win.h; ++j) {
        for (int i = 0; i < win.w; ++i) {
            const std::size_t ti = static_cast<std::size_t>(j) * static_cast<std::size_t>(win.w) +
                                   static_cast<std::size_t>(i);
            if (colored[ti]) {
                continue;
            }
            if (!is_victim(map[ti].face >= 0, victims_are_chart)) {
                continue;
            }
            double acc[3] = {0.0, 0.0, 0.0};
            int cnt = 0;
            const int di[4] = {-1, 1, 0, 0};
            const int dj[4] = {0, 0, -1, 1};
            for (int k = 0; k < 4; ++k) {
                const int ni = i + di[k];
                const int nj = j + dj[k];
                if (ni < 0 || ni >= win.w || nj < 0 || nj >= win.h) {
                    continue;
                }
                const std::size_t nidx =
                    static_cast<std::size_t>(nj) * static_cast<std::size_t>(win.w) +
                    static_cast<std::size_t>(ni);
                if (!colored[nidx]) {
                    continue;
                }
                for (int c = 0; c < 3; ++c) {
                    acc[c] += static_cast<double>(colors[nidx][static_cast<std::size_t>(c)]);
                }
                cnt += 1;
            }
            if (cnt == 0) {
                continue;
            }
            const double inv = 1.0 / static_cast<double>(cnt);
            for (int c = 0; c < 3; ++c) {
                colors_out[ti][static_cast<std::size_t>(c)] = static_cast<float>(acc[c] * inv);
            }
            colored_out[ti] = 1;
            changed += 1;
        }
    }
    return changed;
}

/// One view's contribution at one texel under natural blending: the blend
/// weight (cos^2 of the viewing angle times the image-border taper) and the
/// colour-corrected sample clamped to the 8-bit range. Returns false where the
/// view does not cover the texel. Shared by both blending passes so the colour
/// pass and the page rebuild agree bit for bit.
bool natural_sample(const PreparedView& pv, std::size_t v, const Eigen::Vector3d& X,
                    const Eigen::Vector3d& n, const TexelTaps* taps,
                    const std::vector<std::array<double, 3>>& gains,
                    const std::vector<std::array<double, 3>>& offsets, bool color_correction,
                    double& w, double (&val)[3]) {
    double samp[3] = {0.0, 0.0, 0.0};
    double taper = 1.0;
    if (!sample_prepared_aa(pv, X, taps, samp, &taper)) {
        return false;
    }
    const Eigen::Vector3d d = pv.C - X;
    const double dist2 = d.squaredNorm();
    if (dist2 < kMinViewDistance * kMinViewDistance) {
        return false;
    }
    const double cosang = n.dot(d / std::sqrt(dist2));
    if (cosang <= 0.0) {
        return false;
    }
    w = cosang * cosang * taper;
    for (int c = 0; c < 3; ++c) {
        const double g = color_correction ? gains[v][static_cast<std::size_t>(c)] : 1.0;
        const double o = color_correction ? offsets[v][static_cast<std::size_t>(c)] : 0.0;
        val[c] = std::clamp(samp[c] * g + o, 0.0, 255.0);
    }
    return true;
}

/// Natural blending: every visible view contributes a full-page image and a
/// weight map (zero where the view does not cover the texel); the pages are
/// mixed band by band (Burt-Adelson multi-band blend). Where a view has no
/// weight its image holds a stand-in (the weighted average of the views that
/// do cover the texel, extended a few texels past the charts) so the pyramid
/// low-pass does not pull in black.
///
/// Memory does not grow with the number of views: the colour pass keeps only
/// per-texel averages, then each view's page and weight map are rebuilt one at
/// a time from the faces that view sees and folded into a streaming
/// MultibandAccumulator. Views are added in increasing index order, the same
/// order the all-pages version summed them in.
void blend_natural(const Mesh& mesh, const std::vector<PreparedView>& views,
                   const FaceViews& face_views, const std::vector<TexelRef>& map,
                   const std::vector<std::array<double, 3>>& gains,
                   const std::vector<std::array<double, 3>>& offsets, int size,
                   bool color_correction, bool anti_aliasing, const ViewFilter* filter,
                   std::vector<std::array<float, 3>>& colors, std::vector<std::uint8_t>& colored) {
    const std::size_t nv = views.size();
    const std::size_t nf = face_views.visible.size();
    const std::size_t ntex = static_cast<std::size_t>(size) * static_cast<std::size_t>(size);

    // Per view: the faces it sees, with the view's position in that face's list.
    std::vector<std::vector<std::pair<int, int>>> view_faces(nv);
    for (std::size_t f = 0; f < nf; ++f) {
        const std::vector<int>& vis = face_views.visible[f];
        for (std::size_t k = 0; k < vis.size(); ++k) {
            view_faces[static_cast<std::size_t>(vis[k])].emplace_back(static_cast<int>(f),
                                                                      static_cast<int>(k));
        }
    }

    // Texels grouped by face (ascending texel index inside a face).
    std::vector<std::size_t> face_start(nf + 1, 0);
    for (std::size_t ti = 0; ti < ntex; ++ti) {
        if (map[ti].face >= 0) {
            face_start[static_cast<std::size_t>(map[ti].face) + 1] += 1;
        }
    }
    for (std::size_t f = 0; f < nf; ++f) {
        face_start[f + 1] += face_start[f];
    }
    std::vector<std::uint32_t> face_texels(face_start[nf]);
    {
        std::vector<std::size_t> cursor(face_start.begin(), face_start.end() - 1);
        for (std::size_t ti = 0; ti < ntex; ++ti) {
            if (map[ti].face >= 0) {
                face_texels[cursor[static_cast<std::size_t>(map[ti].face)]++] =
                    static_cast<std::uint32_t>(ti);
            }
        }
    }

    // With a view filter the kept subset depends on the texel: remember it as
    // one bit per entry of the face's visible list, byte-aligned per texel so
    // parallel writers never share a byte.
    std::vector<std::size_t> kept_base;
    std::vector<std::uint8_t> kept_bits;
    if (filter != nullptr) {
        kept_base.assign(nf + 1, 0);
        for (std::size_t f = 0; f < nf; ++f) {
            const std::size_t per_texel = (face_views.visible[f].size() + 7) / 8;
            kept_base[f + 1] = kept_base[f] + (face_start[f + 1] - face_start[f]) * per_texel;
        }
        kept_bits.assign(kept_base[nf], 0);
    }

    // Pass A: the weighted average colour per texel.
    const std::ptrdiff_t npos = static_cast<std::ptrdiff_t>(face_texels.size());
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (std::ptrdiff_t pos = 0; pos < npos; ++pos) {
        const std::size_t ti = face_texels[static_cast<std::size_t>(pos)];
        const int i = static_cast<int>(ti % static_cast<std::size_t>(size));
        const int j = static_cast<int>(ti / static_cast<std::size_t>(size));
        const TexelRef& ref = map[ti];
        const int f = ref.face;
        const std::size_t fu = static_cast<std::size_t>(f);
        const Eigen::Vector3i& tri = mesh.faces[fu];
        const Eigen::Vector3d X = static_cast<double>(ref.b[0]) *
                                      mesh.vertices[static_cast<std::size_t>(tri[0])] +
                                  static_cast<double>(ref.b[1]) *
                                      mesh.vertices[static_cast<std::size_t>(tri[1])] +
                                  static_cast<double>(ref.b[2]) *
                                      mesh.vertices[static_cast<std::size_t>(tri[2])];
        TexelTaps taps_storage;
        const TexelTaps* taps = nullptr;
        if (anti_aliasing) {
            taps_storage = make_taps(mesh, f, i, j, size);
            taps = &taps_storage;
        }
        const Eigen::Vector3d n = face_normal(mesh, f);
        double acc[3] = {0.0, 0.0, 0.0};
        double wsum = 0.0;
        const std::vector<int>& vis = face_views.visible[fu];
        std::vector<int> kept_views;
        if (filter != nullptr) {
            kept_views = filter_views(*filter, views, vis, X, gains, color_correction);
        }
        for (int v : (filter != nullptr ? kept_views : vis)) {
            double w = 0.0;
            double val[3] = {0.0, 0.0, 0.0};
            if (!natural_sample(views[static_cast<std::size_t>(v)], static_cast<std::size_t>(v), X,
                                n, taps, gains, offsets, color_correction, w, val)) {
                continue;
            }
            wsum += w;
            for (int c = 0; c < 3; ++c) {
                acc[c] += w * val[c];
            }
        }
        if (filter != nullptr) {
            const std::size_t per_texel = (vis.size() + 7) / 8;
            std::uint8_t* bits = kept_bits.data() + kept_base[fu] +
                                 (static_cast<std::size_t>(pos) - face_start[fu]) * per_texel;
            for (int v : kept_views) {
                for (std::size_t k = 0; k < vis.size(); ++k) {
                    if (vis[k] == v) {
                        bits[k / 8] = static_cast<std::uint8_t>(bits[k / 8] | (1U << (k % 8)));
                    }
                }
            }
        }
        if (wsum > 1e-12) {
            for (int c = 0; c < 3; ++c) {
                colors[ti][static_cast<std::size_t>(c)] = static_cast<float>(acc[c] / wsum);
            }
            colored[ti] = 1;
        }
    }

    // Stand-in colours: the weighted average, grown into holes and a short
    // gutter. Only used to feed the pyramids; texels not in `colored` stay hole.
    const detail::TexelWindow whole{size, 0, 0, size, size};
    std::vector<std::array<float, 3>> fill = colors;
    std::vector<std::uint8_t> fill_ok = colored;
    {
        std::vector<std::array<float, 3>> next = fill;
        std::vector<std::uint8_t> next_ok = fill_ok;
        for (int pass = 0; pass < 16; ++pass) {
            if (jacobi_pass(whole, fill_ok, fill, map, true, next, next_ok) == 0) {
                break;
            }
            fill = next;
            fill_ok = next_ok;
        }
        for (int pass = 0; pass < 8; ++pass) {
            jacobi_pass(whole, fill_ok, fill, map, false, next, next_ok);
            fill = next;
            fill_ok = next_ok;
        }
    }
    Image result(size, size, 3);
    const auto to_u8 = [](float v) {
        return static_cast<std::uint8_t>(std::lround(std::clamp(static_cast<double>(v), 0.0, 255.0)));
    };
    for (int j = 0; j < size; ++j) {
        for (int i = 0; i < size; ++i) {
            const std::size_t ti = static_cast<std::size_t>(j) * static_cast<std::size_t>(size) +
                                   static_cast<std::size_t>(i);
            if (fill_ok[ti] == 0) {
                continue;
            }
            for (int c = 0; c < 3; ++c) {
                result.at(i, j, c) = to_u8(fill[ti][static_cast<std::size_t>(c)]);
            }
        }
    }
    fill = std::vector<std::array<float, 3>>();

    // Pass B: one view at a time. A view's page starts as the stand-in colour on
    // every filled texel (and black elsewhere), which is `result` right now.
    // Where the view samples a texel with a positive weight the page holds the
    // view's own colour instead; a sampled texel with no weight keeps the
    // stand-in unless nothing was filled there.
    MultibandAccumulator accumulator(size, size, 3, MultibandOptions{});
    Image page(size, size, 3);
    FloatImage wt(size, size, 0.0F);
    for (std::size_t v = 0; v < nv; ++v) {
        if (view_faces[v].empty()) {
            continue;
        }
        std::copy(result.data(), result.data() + result.size_bytes(), page.data());
        std::fill(wt.pixels().begin(), wt.pixels().end(), 0.0F);
        const std::vector<std::pair<int, int>>& entries = view_faces[v];
        const std::ptrdiff_t nentries = static_cast<std::ptrdiff_t>(entries.size());
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(dynamic, 16)
#endif
        for (std::ptrdiff_t e = 0; e < nentries; ++e) {
            const int f = entries[static_cast<std::size_t>(e)].first;
            const std::size_t slot =
                static_cast<std::size_t>(entries[static_cast<std::size_t>(e)].second);
            const std::size_t fu = static_cast<std::size_t>(f);
            const Eigen::Vector3i& tri = mesh.faces[fu];
            const Eigen::Vector3d n = face_normal(mesh, f);
            const std::size_t per_texel =
                filter != nullptr ? (face_views.visible[fu].size() + 7) / 8 : 0;
            for (std::size_t pos = face_start[fu]; pos < face_start[fu + 1]; ++pos) {
                if (filter != nullptr) {
                    const std::uint8_t* bits =
                        kept_bits.data() + kept_base[fu] + (pos - face_start[fu]) * per_texel;
                    if ((bits[slot / 8] & (1U << (slot % 8))) == 0) {
                        continue;
                    }
                }
                const std::size_t ti = face_texels[pos];
                const int i = static_cast<int>(ti % static_cast<std::size_t>(size));
                const int j = static_cast<int>(ti / static_cast<std::size_t>(size));
                const TexelRef& ref = map[ti];
                const Eigen::Vector3d X = static_cast<double>(ref.b[0]) *
                                              mesh.vertices[static_cast<std::size_t>(tri[0])] +
                                          static_cast<double>(ref.b[1]) *
                                              mesh.vertices[static_cast<std::size_t>(tri[1])] +
                                          static_cast<double>(ref.b[2]) *
                                              mesh.vertices[static_cast<std::size_t>(tri[2])];
                TexelTaps taps_storage;
                const TexelTaps* taps = nullptr;
                if (anti_aliasing) {
                    taps_storage = make_taps(mesh, f, i, j, size);
                    taps = &taps_storage;
                }
                double w = 0.0;
                double val[3] = {0.0, 0.0, 0.0};
                if (!natural_sample(views[v], v, X, n, taps, gains, offsets, color_correction, w,
                                    val)) {
                    continue;
                }
                const float wf = static_cast<float>(w);
                wt.at(i, j) = wf;
                if (wf > 0.0F || fill_ok[ti] == 0) {
                    for (int c = 0; c < 3; ++c) {
                        page.at(i, j, c) = static_cast<std::uint8_t>(std::lround(val[c]));
                    }
                }
            }
        }
        accumulator.add(page, wt);
    }
    accumulator.finish(result);
    for (int j = 0; j < size; ++j) {
        for (int i = 0; i < size; ++i) {
            const std::size_t ti = static_cast<std::size_t>(j) * static_cast<std::size_t>(size) +
                                   static_cast<std::size_t>(i);
            if (colored[ti] == 0) {
                continue;
            }
            for (int c = 0; c < 3; ++c) {
                colors[ti][static_cast<std::size_t>(c)] = static_cast<float>(result.at(i, j, c));
            }
        }
    }
}

/// Unsharp mask over the finished page: out = c + amount * (c - blur(c)), a
/// 7-tap Gaussian (sigma 1 px) normalised over covered texels only so empty
/// texels never darken an edge. Serial and deterministic.
void sharpen_page(const detail::TexelWindow& win, float strength,
                  const std::vector<std::uint8_t>& colored,
                  std::vector<std::array<float, 3>>& colors) {
    constexpr int kRadius = 3;
    float kernel[2 * kRadius + 1];
    for (int d = -kRadius; d <= kRadius; ++d) {
        kernel[d + kRadius] = static_cast<float>(std::exp(-0.5 * static_cast<double>(d * d)));
    }
    const int width = win.w;
    const int height = win.h;
    const std::size_t n = win.count();
    // Planes: 0..2 = colour * mask, 3 = mask.
    std::array<std::vector<float>, 4> src;
    std::array<std::vector<float>, 4> tmp;
    std::array<std::vector<float>, 4> blur;
    for (std::size_t p = 0; p < 4; ++p) {
        src[p].assign(n, 0.0F);
        tmp[p].assign(n, 0.0F);
        blur[p].assign(n, 0.0F);
    }
    for (std::size_t ti = 0; ti < n; ++ti) {
        if (colored[ti] != 0) {
            for (std::size_t c = 0; c < 3; ++c) {
                src[c][ti] = colors[ti][c];
            }
            src[3][ti] = 1.0F;
        }
    }
    const auto at = [width](int x, int y) {
        return static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x);
    };
    for (std::size_t p = 0; p < 4; ++p) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                float acc = 0.0F;
                for (int d = -kRadius; d <= kRadius; ++d) {
                    const int xx = std::clamp(x + d, 0, width - 1);
                    acc += kernel[d + kRadius] * src[p][at(xx, y)];
                }
                tmp[p][at(x, y)] = acc;
            }
        }
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                float acc = 0.0F;
                for (int d = -kRadius; d <= kRadius; ++d) {
                    const int yy = std::clamp(y + d, 0, height - 1);
                    acc += kernel[d + kRadius] * tmp[p][at(x, yy)];
                }
                blur[p][at(x, y)] = acc;
            }
        }
    }
    const float amount = strength * 0.5F;
    for (std::size_t ti = 0; ti < n; ++ti) {
        if (colored[ti] == 0 || blur[3][ti] <= 1e-6F) {
            continue;
        }
        for (std::size_t c = 0; c < 3; ++c) {
            const float soft = blur[c][ti] / blur[3][ti];
            colors[ti][c] = colors[ti][c] + amount * (colors[ti][c] - soft);
        }
    }
}

/// The per-view gains and offsets of a bake: identity unless colour correction
/// is on, then the gain-only solve or (calibrate_colors) the affine one. A pure
/// function of the mesh, views and face views, so the single-pass and tiled
/// bakers share it.
void solve_view_levels(const Mesh& mesh, const std::vector<PreparedView>& prepared,
                       const FaceViews& face_views, const BakeOptions& options,
                       std::vector<std::array<double, 3>>& gains,
                       std::vector<std::array<double, 3>>& offsets) {
    gains.assign(prepared.size(), {1.0, 1.0, 1.0});
    offsets.assign(prepared.size(), {0.0, 0.0, 0.0});
    if (options.color_correction && options.blending != BlendingMode::Disabled && !prepared.empty()) {
        if (options.calibrate_colors) {
            const std::vector<ViewLevel> levels =
                solve_levels(mesh, prepared, face_views, static_cast<double>(options.brightness_tolerance));
            for (std::size_t v = 0; v < levels.size(); ++v) {
                gains[v] = levels[v].gain;
                offsets[v] = levels[v].offset;
            }
        } else {
            gains = solve_gains(mesh, prepared, face_views);
        }
    }
}

/// Stages 5 and 6 and the sharpening, over one window. `fill_passes` caps the
/// hole-fill Jacobi passes (the whole page uses size*size, which no fill reaches).
void finish_window(const BakeOptions& options, const detail::TexelWindow& win,
                   const std::vector<TexelRef>& map, int fill_passes,
                   std::vector<std::array<float, 3>>& colors,
                   std::vector<std::uint8_t>& colored) {
    // Stage 5: fill in-chart holes from already-coloured neighbours (any chart),
    // Jacobi-style until a pass changes nothing. `colored` gates the write, so a
    // texel joined in mid-fill cannot cascade within the same pass.
    if (options.fill_holes) {
        std::vector<std::array<float, 3>> next_colors = colors;
        std::vector<std::uint8_t> next_colored = colored;
        for (int pass = 0; pass < fill_passes; ++pass) {
            const std::size_t changed =
                jacobi_pass(win, colored, colors, map, true, next_colors, next_colored);
            colors = next_colors;
            colored = next_colored;
            if (changed == 0) {
                break;
            }
        }
    }

    // Stage 6: gutter dilation. Grow outward from chart colour for exactly
    // dilation_px passes (a non-zero count terminates by construction); every
    // texel still empty afterwards stays black.
    if (options.dilation_px > 0) {
        std::vector<std::array<float, 3>> next_colors = colors;
        std::vector<std::uint8_t> next_colored = colored;
        for (int pass = 0; pass < options.dilation_px; ++pass) {
            jacobi_pass(win, colored, colors, map, false, next_colors, next_colored);
            colors = next_colors;
            colored = next_colored;
        }
    }

    if (options.sharpening > 0.0F) {
        sharpen_page(win, options.sharpening, colored, colors);
    }
}

/// Quantise one texel's colour to 8-bit RGB (clamped, rounded).
void store_rgb(const std::array<float, 3>& colour, std::uint8_t* rgb) {
    for (std::size_t c = 0; c < 3; ++c) {
        const double v = std::clamp(static_cast<double>(colour[c]), 0.0, 255.0);
        rgb[c] = static_cast<std::uint8_t>(std::lround(v));
    }
}

}  // namespace

namespace detail {

int FaceViewLookup::best(int face) const {
    if (all_ != nullptr) {
        return all_->best[static_cast<std::size_t>(face)];
    }
    const std::size_t i = local(face);
    return i < faces_.size() ? best_[i] : -1;
}

const std::vector<int>& FaceViewLookup::visible(int face) const {
    if (all_ != nullptr) {
        return all_->visible[static_cast<std::size_t>(face)];
    }
    static const std::vector<int> kNone;
    const std::size_t i = local(face);
    return i < faces_.size() ? visible_[i] : kNone;
}

std::size_t FaceViewLookup::local(int face) const {
    const auto it = std::lower_bound(faces_.begin(), faces_.end(), face);
    if (it == faces_.end() || *it != face) {
        return faces_.size();
    }
    return static_cast<std::size_t>(it - faces_.begin());
}

int tile_halo(const BakeOptions& options, int fill_passes) {
    int halo = options.dilation_px;
    if (options.fill_holes) {
        halo += fill_passes;
    }
    if (options.sharpening > 0.0F) {
        halo += kSharpenRadius;
    }
    return halo;
}

struct BakeEngine::Impl {
    const Mesh* mesh = nullptr;
    std::vector<PreparedView> prepared;
    std::vector<std::array<double, 3>> gains;
    std::vector<std::array<double, 3>> offsets;
    ViewFilter filter;
    bool filtering = false;
    BakeOptions options;
    int size = 0;
};

BakeEngine::BakeEngine(const Mesh& mesh, const std::vector<TexView>& views,
                       const FaceViews& face_views, int texture_size, const BakeOptions& options)
    : impl_(std::make_unique<Impl>()) {
    validate_inputs(mesh, views, face_views, texture_size, options);
    impl_->mesh = &mesh;
    impl_->options = options;
    impl_->size = texture_size;
    impl_->prepared = prepare_views(views);
    solve_view_levels(mesh, impl_->prepared, face_views, options, impl_->gains, impl_->offsets);
    impl_->filtering = options.remove_ghosts || options.out_of_focus_filter;
    if (impl_->filtering) {
        impl_->filter = build_view_filter(impl_->prepared, options);
    }
}

BakeEngine::~BakeEngine() = default;

bool BakeEngine::tileable() const {
    return impl_->options.blending != BlendingMode::Natural;
}

std::uint64_t BakeEngine::window_bytes(std::size_t texels, const BakeOptions& options) {
    // Per texel: the texel map (16), colours and their staging copy (24), the two
    // coverage flags (2) and the output (3); sharpening adds four float planes
    // three times over.
    std::uint64_t per_texel = 16 + 24 + 2 + 3;
    if (options.sharpening > 0.0F) {
        per_texel += 48;
    }
    return static_cast<std::uint64_t>(texels) * per_texel;
}

std::size_t BakeEngine::bake_rect(const TexelWindow& core, int fill_passes,
                                  const std::vector<int>& faces, const FaceViewLookup& lookup,
                                  std::vector<std::uint8_t>& rgb) const {
    const Impl& m = *impl_;
    if (!tileable()) {
        throw ValueError("bake_rect: natural blending cannot be baked tile by tile");
    }
    const int halo = tile_halo(m.options, fill_passes);
    TexelWindow win;
    win.size = core.size;
    win.x0 = std::max(core.x0 - halo, 0);
    win.y0 = std::max(core.y0 - halo, 0);
    win.w = std::min(core.x0 + core.w + halo, core.size) - win.x0;
    win.h = std::min(core.y0 + core.h + halo, core.size) - win.y0;

    const std::vector<TexelRef> map = build_texel_map(*m.mesh, win, &faces);
    std::vector<std::array<float, 3>> colors(win.count(), {0.0F, 0.0F, 0.0F});
    std::vector<std::uint8_t> colored(win.count(), 0);
    colour_texels(*m.mesh, m.prepared, lookup, map, m.gains, m.offsets, win, m.options.blending,
                  m.options.color_correction, m.options.anti_aliasing,
                  m.filtering ? &m.filter : nullptr, colors, colored);
    finish_window(m.options, win, map, fill_passes, colors, colored);

    std::size_t unresolved = 0;
    rgb.assign(core.count() * 3, 0);
    for (int j = 0; j < core.h; ++j) {
        for (int i = 0; i < core.w; ++i) {
            const std::size_t src = static_cast<std::size_t>(core.y0 + j - win.y0) *
                                        static_cast<std::size_t>(win.w) +
                                    static_cast<std::size_t>(core.x0 + i - win.x0);
            if (m.options.fill_holes && map[src].face >= 0 && colored[src] == 0) {
                ++unresolved;
            }
            store_rgb(colors[src], rgb.data() + (static_cast<std::size_t>(j) *
                                                     static_cast<std::size_t>(core.w) +
                                                 static_cast<std::size_t>(i)) *
                                                    3);
        }
    }
    return unresolved;
}

}  // namespace detail

Image bake_texture(const Mesh& mesh, const std::vector<TexView>& views,
                   const FaceViews& face_views, int texture_size, const BakeOptions& options) {
    validate_inputs(mesh, views, face_views, texture_size, options);

    const std::vector<PreparedView> prepared = prepare_views(views);
    const detail::TexelWindow whole{texture_size, 0, 0, texture_size, texture_size};
    const std::vector<TexelRef> map = build_texel_map(mesh, whole, nullptr);

    // Gains come first: the colour pass consumes them.
    std::vector<std::array<double, 3>> gains;
    std::vector<std::array<double, 3>> offsets;
    solve_view_levels(mesh, prepared, face_views, options, gains, offsets);

    const std::size_t n = static_cast<std::size_t>(texture_size) *
                          static_cast<std::size_t>(texture_size);

    // Opt-in device path (colour pass, hole fill and dilation on the GPU). It
    // declines, or falls back after a counted failure, by returning false, and
    // the CPU stages below then run exactly as before.
    // Natural / Min / Max, supersampling and sharpening exist only on the CPU
    // path, so the device path declines whenever one of them is requested.
    const bool cpu_only = options.blending == BlendingMode::Natural ||
                          options.blending == BlendingMode::Min ||
                          options.blending == BlendingMode::Max || options.anti_aliasing ||
                          options.sharpening > 0.0F || options.calibrate_colors ||
                          options.remove_ghosts || options.out_of_focus_filter;
    if (!cpu_only && bake_gpu_supported(views, texture_size)) {
        std::vector<std::int32_t> texel_face(n);
        std::vector<float> texel_bary(n * 3);
        for (std::size_t ti = 0; ti < n; ++ti) {
            texel_face[ti] = map[ti].face;
            for (std::size_t k = 0; k < 3; ++k) {
                texel_bary[ti * 3 + k] = map[ti].b[k];
            }
        }
        Image page;
        if (bake_texture_device(mesh, views, face_views, texel_face, texel_bary, gains,
                                texture_size, options, page)) {
            return page;
        }
    }

    std::vector<std::array<float, 3>> colors(n, {0.0F, 0.0F, 0.0F});
    std::vector<std::uint8_t> colored(n, 0);

    ViewFilter view_filter;
    const bool filtering = options.remove_ghosts || options.out_of_focus_filter;
    if (filtering) {
        view_filter = build_view_filter(prepared, options);
    }
    const ViewFilter* filter = filtering ? &view_filter : nullptr;

    if (options.blending == BlendingMode::Natural) {
        blend_natural(mesh, prepared, face_views, map, gains, offsets, texture_size,
                      options.color_correction, options.anti_aliasing, filter, colors, colored);
    } else {
        colour_texels(mesh, prepared, detail::FaceViewLookup(face_views), map, gains, offsets,
                      whole, options.blending, options.color_correction, options.anti_aliasing,
                      filter, colors, colored);
    }

    finish_window(options, whole, map, texture_size * texture_size, colors, colored);

    Image out(texture_size, texture_size, 3);
    for (std::size_t ti = 0; ti < n; ++ti) {
        const auto x = static_cast<int>(ti % static_cast<std::size_t>(texture_size));
        const auto y = static_cast<int>(ti / static_cast<std::size_t>(texture_size));
        std::uint8_t rgb[3];
        store_rgb(colors[ti], rgb);
        out.at(x, y, 0) = rgb[0];
        out.at(x, y, 1) = rgb[1];
        out.at(x, y, 2) = rgb[2];
    }
    return out;
}

std::vector<ViewLevel> estimate_view_levels(const Mesh& mesh, const std::vector<TexView>& views,
                                            const FaceViews& face_views, double tolerance) {
    if (face_views.best.size() != mesh.faces.size() ||
        face_views.visible.size() != mesh.faces.size()) {
        throw ValueError("estimate_view_levels: face_views size does not match faces");
    }
    for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
        const int b = face_views.best[f];
        bool ok = b >= -1 && (b < 0 || static_cast<std::size_t>(b) < views.size());
        for (int vis : face_views.visible[f]) {
            ok = ok && vis >= 0 && static_cast<std::size_t>(vis) < views.size();
        }
        if (!ok) {
            throw ValueError("estimate_view_levels: face_views references an unknown view");
        }
    }
    return solve_levels(mesh, prepare_views(views), face_views, tolerance);
}

}  // namespace alphashape::texturing
